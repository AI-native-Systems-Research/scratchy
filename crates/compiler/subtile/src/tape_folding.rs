// SPDX-License-Identifier: Apache-2.0
//! THE TAPE FOLDER — which tape steps a target computes inside another step's fused command.
//!
//! A target's kernels fuse: a residual add into the norm that reads it, an activation into the
//! multiply it gates, a query rotation into the rope that appends K/V. WHICH fusions a target has
//! is a target fact, declared as a [`FusionTable`]: the patterns that apply, in which order, over
//! which op kinds, and the fused command each fold becomes. Facts about one model (whether its
//! projections fold) arrive as [`ModelFoldFacts`]. The matching that honours them is the same for
//! every target and lives here.
//!
//! The pass reads the UNROLLED tape — a step's operands are the tape's dataflow, its op is its
//! source provenance — and decides for every step: kept, absorbed into another step's fused
//! command, an epilogue another step's command writes, or the driver of fusions. The decisions are
//! an overlay keyed on the [`SlotId`] each step writes. The tape itself is untouched, so the
//! re-roll and the layer-loop search see exactly the tape they saw before.
//!
//! The rules:
//! - fusion legality counts CONSUMERS: every step operand, plus one for the result — except the
//!   operands a table declares are not dataflow ([`CountedOperands`]);
//! - patterns apply in SWEEPS: a sweep walks the steps in source-op order and, at each step,
//!   applies every pattern of the sweep driven by that step's kind, in table order; a later sweep
//!   sees what an earlier one absorbed;
//! - a step already absorbed is never absorbed again, except by a gated activation's
//!   projections, which fold unconditionally once the activation has.

use std::collections::BTreeMap;

use crate::handoff::{LoweredDecode, SourceBinding};
use crate::lower::{GemmWeight, InputRef, OpDesc};
use crate::ops::SubOpKind;
use crate::subtile_ir::{
    ExpertBundle, KvOperand, NumExperts, RowScale, SubOp, SubtileIR, TensorId, TopK,
};
use crate::subtile_tape::{SlotId, SubtileTape};
use crate::tape_colouring::FoldFacts;
use crate::tape_steps::{Operand, OperandIx, StepPos, TapeReadError, read_steps};
use scratchy_ir::model_facts::{QueryHeads, RotWindow};
use scratchy_tensors::stored::Row;

/// Operand `operand` of the step writing `step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepOperand {
    pub step: SlotId,
    pub operand: OperandIx,
}

/// For `kind`, only the operands before `before` are dataflow a fold counts; the rest name a buffer
/// another step wrote (an attention's new K/V are the cache its rope appended to).
#[derive(Clone, Copy, Debug)]
pub struct CountedOperands {
    pub kind: SubOpKind,
    pub before: OperandIx,
}

/// An activation a gated fold absorbs, and the fused command each form of the fold becomes.
#[derive(Clone, Copy, Debug)]
pub struct GatedKernel<K> {
    pub activation: SubOpKind,
    /// The gate and up projections stay separate commands.
    pub split: K,
    /// The gate and up projections fold in too.
    pub fused: K,
}

/// One structural fusion pattern: op-kind roles a target's table fills, and the fused command it
/// becomes. Operand positions are the op vocabulary's own (see each [`SubOp`]'s docs).
#[derive(Clone, Copy, Debug)]
pub enum FoldPattern<K: 'static> {
    /// A `driver` absorbs the closest preceding unabsorbed `sibling` (a rope append and the query
    /// rotation of the same attention).
    Sibling {
        driver: SubOpKind,
        sibling: SubOpKind,
        kernel: K,
    },
    /// `norm(sub(x, mean(x)))`: the sub (the norm's operand 0) and the mean (the sub's operand 1)
    /// fold into the norm. A single-consumer norm that a `bias` step reads as its operand 0 becomes
    /// `biased`, whose command writes that step's buffer: the step is its epilogue.
    CentredNorm {
        norm: SubOpKind,
        sub: SubOpKind,
        mean: SubOpKind,
        bias: SubOpKind,
        kernel: K,
        biased: K,
    },
    /// `norm(add(..))`: the add folds into ONE norm reading it — of the unabsorbed norms reading
    /// it as operand 0, the first in the canonical graph's node order. The add may have other
    /// readers.
    ResidualNorm {
        norm: SubOpKind,
        add: SubOpKind,
        kernel: K,
    },
    /// `mul(act(gate), up)`: the activation (the mul's operand 0) folds into the mul; when the
    /// model folds projections, so do the activation's operand-0 and the mul's operand-1
    /// producers.
    Gated {
        mul: SubOpKind,
        activations: &'static [GatedKernel<K>],
    },
    /// A `rope` that absorbed its query rotation, whose Q (the rotation's operand 0) and K (its
    /// operand 0) chains peel back through single-consumer row-preserving views, `gain_norm`s and
    /// `unit_norm`s to the raw projections — firing only when its V (operand 3) IS a
    /// single-consumer `unit_norm`.
    NormedRope {
        rope: SubOpKind,
        gain_norm: SubOpKind,
        unit_norm: SubOpKind,
        kernel: K,
    },
    /// `scale(add(norm(delta, gain), residual), w)`: the add and the norm fold into the scale.
    NormAddScale {
        scale: SubOpKind,
        add: SubOpKind,
        norm: SubOpKind,
        kernel: K,
    },
    /// `add(norm(delta, gain), residual)`, the norm either operand and read by the add alone: the
    /// norm folds into the add. Apply it after the folds that take the add or the norm with more.
    NormAdd {
        add: SubOpKind,
        norm: SubOpKind,
        kernel: K,
    },
    /// An expert activation over its rows — `act(gate, up)`, or an ungated expert's `act(up)` —
    /// with the `matmul`s it reads (operands 0 and 1, or 0 alone), each read by the activation
    /// alone, folded into it.
    ExpertActivation {
        act: SubOpKind,
        matmul: SubOpKind,
        kernel: K,
    },
    /// `combine(unsort(matmul(..)), scores)`: the unsort (the combine's operand 0) and the
    /// `matmul` whose rows it unsorts (its operand 0), each read by the next alone, fold into the
    /// combine.
    ExpertCombined {
        combine: SubOpKind,
        unsort: SubOpKind,
        matmul: SubOpKind,
        kernel: K,
    },
    /// A router's routing, driven at its `top_k` step. The `sort` it reads folds into it, and so
    /// does the `pre` step the sort reads when the sort and the `gather` are its only readers.
    /// The `gather` of the top-k scores (operand 0 the sort's logits, operand 1 the top-k) and
    /// the steps the scores then pass through, each the sole reader of the last, are its
    /// epilogues: at most one per `tail` stage, the stages in order.
    Route {
        top_k: SubOpKind,
        sort: SubOpKind,
        pre: &'static [SubOpKind],
        gather: SubOpKind,
        tail: &'static [&'static [SubOpKind]; ROUTE_TAIL_STAGES],
        kernel: K,
    },
    /// A KV `writer`'s codec encodes — the K and V `encode` steps the codec expanded it into, each
    /// reading back rows the writer just wrote — fold into the writer, which encodes the rows it
    /// holds. Apply it after the writer's own folds: it extends whatever command they made.
    Encoded {
        writer: SubOpKind,
        encode: SubOpKind,
        kernel: K,
    },
    /// A `norm` that only `readers` read, each once, as its operand 0, folds into every one of
    /// them: each normalizes the norm's input as it loads it. Only on a model whose matvecs take
    /// their ends ([`ModelFoldFacts::matvec_ends`]), and whose weight-carrying readers take the
    /// norm at that ([`ModelFoldFacts::matvec_norms`]); apply it before the folds that take a
    /// norm whole.
    NormedMatvecs {
        norm: SubOpKind,
        readers: &'static [NormReader],
        kernel: K,
    },
    /// A routing — its `top_k` step's [`Route`](Self::Route) fold — whose picks only the `sort`
    /// reads, for steps other folds took into commands, and whose scores only such commands read,
    /// folds into the first of those commands: it routes each of its rows itself, from the
    /// logits, and stores the picks and scores the later ones read. Apply it after those folds
    /// and the routing's. Only in [`RoutedBands`]: through the bands' rows, and never over a bake
    /// that groups its pairs by expert — its sorted copy of the rows needs every row's picks
    /// before it runs, not just the routing row's own. No model fact of its own: the expert
    /// command reads the logits where the routing command did, and the fold moves none of their
    /// producers, so whatever ends the logits carry are already on them.
    RoutedExperts {
        top_k: SubOpKind,
        sort: SubOpKind,
        bands: &'static RoutedBands,
        kernel: K,
    },
    /// An `anchor` (a matmul whose weight a row of `weights` accepts, when it carries one) read by
    /// one step alone, down a chain of such steps: at most a `bias`, then a `scale`, then a `gate_scale` reading the chain as its
    /// operand 0 (`chain + shared · σ(g)`), then a residual `add` reading the chain as either
    /// operand — each stage the target's anchor computes, and every operand outside the chain
    /// computed before the anchor. The chain folds into the anchor, which computes it as it
    /// stores its rows: the steps before the last are absorbed, the last is its epilogue. A chain
    /// without an add ends before a step of `gated` kinds (the gated folds take a matmul whole).
    /// Only on a model whose matvecs take their ends ([`ModelFoldFacts::matvec_ends`]).
    MatvecEpilogue {
        anchor: SubOpKind,
        weights: Option<&'static [Row]>,
        bias: Option<SubOpKind>,
        scale: Option<SubOpKind>,
        gate_scale: Option<SubOpKind>,
        add: SubOpKind,
        gated: &'static [SubOpKind],
        kernel: K,
    },
    /// A one-row step's decode `attention` — one that runs on a decode step, which every one-row
    /// step is — absorbs the `rope` KV writer its query (operand 0) comes out of: it ropes the
    /// query, writes the row and reads the step's own key itself. Only a writer whose every fold
    /// is one of `writers`, unabsorbed, whose outputs no step that runs on a decode step reads but
    /// the attention, and only an attention whose class's values sit where the target's fused
    /// kernel reads them (`values`). Apply it after the writer's own folds.
    RopedAttention {
        attention: SubOpKind,
        rope: SubOpKind,
        writers: &'static [K],
        values: scratchy_ir::model_facts::ValuesAt,
        kernel: K,
    },
    /// An attention whose values lead its key rows, over more rows than
    /// [`OwnRowsForm::rows_past`], enough that decompressing them pays ([`Decompression::pays`]), attends to the step's own rows through
    /// their decompressions ([`Decompression::of`]): each head's keys, the rows' value lanes through
    /// the weight of the per-head matmul its query's leading lanes came out of, then the rows' rot
    /// window; each head's values, the same lanes through the weight of the per-head matmul that
    /// alone reads the attention; and a dense attention over them whose softmax continues the
    /// attention's over each sequence's cached prefix alone. The command reads the query's source
    /// beside its operands ([`FusedShape::DecompressedOwnRows`]'s `query`, kept live through it, its
    /// last use: the command may write it). The output matmul is its epilogue: the command projects the prefix's attention into the
    /// matmul's buffer, and the dense attention finishes there. Only where the target takes the
    /// widths and both weights ([`OwnRowsForm::takes`]).
    DecompressedOwnRows { form: OwnRowsForm, kernel: K },
    /// A `concat` whose parts land in place in its rows ([`ConcatPart`]): a part that a per-head
    /// view makes of a per-head matmul, one head a row (each head's lanes the part's width), is
    /// written by the matmul's command straight into its column window of the concat's rows; a
    /// norm writes its rows into its window, reading a column window of a wider row in place; a
    /// part that is a column window of a wider row is copied from that row, or, where the part is
    /// the rot window of the rope that alone reads the concat (one head a row), copied in rotated
    /// by that rope. Each producer folded is read by the concat alone; the concat copies only the
    /// parts left. A part landing in place is a column window of the concat's buffer, with no
    /// buffer of its own. Fires where at least one part lands in place.
    ConcatParts { kernel: K },
    /// Up to `max` free `matmul`s reading the same operand 0 — the q, k and v projections off one
    /// norm — all at one scheme a row of `weights` accepts, whose output widths fall in the same
    /// one of `bands`, fold into the first on the tape: one command over several weights that
    /// shares the input. Each other matmul is the command's epilogue, so every output keeps its
    /// own buffer. A matmul a step of `gated` kinds reads is left to the gated folds, which take it whole; one in no band never folds.
    SiblingMatmuls {
        matmul: SubOpKind,
        weights: &'static [Row],
        max: u8,
        bands: &'static [ColsBand],
        gated: &'static [SubOpKind],
        kernel: K,
    },
}

/// What a target's decompressed own rows ([`FoldPattern::DecompressedOwnRows`]) take: its
/// declared facts, each its kernels' own.
#[derive(Clone, Copy, Debug)]
pub struct OwnRowsForm {
    /// The rows past which the target's kernels take the form.
    pub rows_past: StepRows,
    /// The head dims the dense attention is instantiated at: a decompressed key head (its
    /// un-rotated lanes and its rot window) as wide as a value head is one of them.
    pub head_dims: &'static [u32],
    /// The lanes the per-head decompressions tile by: the value lanes of a key row, a key head's
    /// un-rotated lanes and a value head are whole multiples of them.
    pub lanes: DecompressionLanes,
    /// The rows the per-head decompressions take a weight at, one kernel each.
    pub formats: &'static [Row],
}

/// A row of one of a target's [`OwnRowsForm`] tables, minted by [`OwnRowsForm::takes`] alone: the
/// target reads its kernel at the row, with nothing left to look up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableRow(usize);

impl TableRow {
    /// The row's index.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// What [`OwnRowsForm::takes`] found: the rows of the target's tables the form runs at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnRowsTaken {
    /// The keys' decompression's format: a row of [`OwnRowsForm::formats`].
    pub keys: TableRow,
    /// The values' decompression's format: a row of [`OwnRowsForm::formats`].
    pub values: TableRow,
    /// A decompressed head's width: a row of [`OwnRowsForm::head_dims`].
    pub head: TableRow,
}

impl OwnRowsForm {
    /// Whether the form takes decompression `d` at `rows` rows: past [`Self::rows_past`], where
    /// it pays ([`Decompression::pays`]). The one rule both the fold and a target's grouping of
    /// its buckets by what they fold ([`Self::decompressed`]) read.
    pub const fn decompresses(&self, d: &Decompression, rows: StepRows) -> bool {
        rows.get() > self.rows_past.get() && d.pays(rows)
    }

    /// Whether each op of `ops` is an attention whose values lead its key rows, its own rows the
    /// form decompresses
    /// at `rows` rows ([`Self::decompresses`]).
    pub fn decompressed(&self, ops: &[OpDesc], rows: StepRows) -> Vec<bool> {
        (0..ops.len())
            .map(|i| Decompression::of(ops, i).is_some_and(|d| self.decompresses(&d, rows)))
            .collect()
    }

    /// The rows of the form's tables decompression `d` runs at; `None` where the form does not
    /// take it.
    pub fn takes(&self, d: &Decompression) -> Option<OwnRowsTaken> {
        let format = |w: GemmWeight| {
            (self.formats.iter())
                .position(|row| row.accepts(w.scheme()))
                .map(TableRow)
        };
        let w = d.widths;
        let lanes = [w.key_values.get(), w.unrotated.get(), w.value.get()];
        let tiles = w.head().get() == w.value.get()
            && lanes.iter().all(|l| l.is_multiple_of(self.lanes.get()));
        let head = (self.head_dims.iter()).position(|h| *h == w.head().get());
        Some(OwnRowsTaken {
            keys: format(d.embed_weight)?,
            values: format(d.unembed_weight)?,
            head: head.filter(|_| tiles).map(TableRow)?,
        })
    }
}

scratchy_tensors::positive! {
    /// The rows one step of a bucket runs.
    StepRows(u32),
    /// The lanes a target's per-head decompressions tile by ([`OwnRowsForm::lanes`]).
    DecompressionLanes(u32),
    /// A query head's lanes before its rot window: the lanes the per-head matmul it came out of
    /// wrote, and its key's decompression gives ([`OwnRowsWidths`]).
    UnrotatedLanes(u32),
}

/// The widths an attention's own rows decompress at ([`Decompression`]), and the lane
/// pairing their rot windows rotate in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OwnRowsWidths {
    heads: QueryHeads,
    key_values: scratchy_ir::model_facts::ValueDim,
    unrotated: UnrotatedLanes,
    rot: scratchy_ir::model_facts::RotDim,
    value: scratchy_ir::model_facts::ValueDim,
    pairing: scratchy_ir::model_facts::RopePairing,
}

impl OwnRowsWidths {
    /// The query heads.
    pub const fn heads(self) -> QueryHeads {
        self.heads
    }
    /// A key row's value lanes: what each head's matmuls decompress.
    pub const fn key_values(self) -> scratchy_ir::model_facts::ValueDim {
        self.key_values
    }
    /// A decompressed key head's lanes before its rot window.
    pub const fn unrotated(self) -> UnrotatedLanes {
        self.unrotated
    }
    /// A key row's rot window's lanes, a decompressed key head's after its un-rotated ones.
    pub const fn rot(self) -> scratchy_ir::model_facts::RotDim {
        self.rot
    }
    /// A decompressed value head's lanes.
    pub const fn value(self) -> scratchy_ir::model_facts::ValueDim {
        self.value
    }
    /// The lane pairing the query's and the key row's rot windows rotate in: the attention's rope's.
    pub const fn pairing(self) -> scratchy_ir::model_facts::RopePairing {
        self.pairing
    }
    /// A decompressed key head's lanes: its un-rotated lanes, then its rot window.
    pub const fn head(self) -> scratchy_ir::model_facts::HeadDim {
        scratchy_ir::model_facts::HeadDim::new(self.unrotated.get() + self.rot.get())
    }
}

/// An attention whose values lead its key rows, its own rows decompressible
/// ([`FoldPattern::DecompressedOwnRows`]):
/// its query a rotation of each head's `[embedding | rot window]`, the embedding a per-head matmul
/// (`embed`) of a query's leading lanes (`query`, read by no op after the attention) and the rot
/// window that query's own; its key row its values (the value lanes the matmuls decompress) then
/// its rot window; and its sole reader a per-head matmul (`unembed`) of its value lanes. Each is a
/// source op of the lowering input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decompression {
    widths: OwnRowsWidths,
    query: usize,
    embed: usize,
    unembed: usize,
    embed_weight: GemmWeight,
    unembed_weight: GemmWeight,
}

impl Decompression {
    /// Attention `i` of `ops`'s decompression; `None` where `i` is no attention of that
    /// form.
    pub(crate) fn of(ops: &[OpDesc], i: usize) -> Option<Self> {
        use scratchy_ir::model_facts::{RotDim, ValueDim, Values};
        let arg = |j: usize, k: usize| match ops[j].inputs.get(k)? {
            InputRef::Op(q) => Some(*q),
            InputRef::Ext(_) => None,
        };
        // The op a chain of views of `j` reads.
        let seen = |mut j: usize| {
            while let SubOp::Reshape { .. } = ops[j].op {
                j = arg(j, 0)?;
            }
            Some(j)
        };
        let SubOp::AttnDecode {
            attention, mask, ..
        } = ops[i].op
        else {
            return None;
        };
        let class = attention.class(mask.class());
        let Values::KeyLeading(key_values) = class.values() else {
            return None;
        };
        let rot = class.rot();
        let rope = attention.rope()?;
        // The query: each head's embedding, then its rot window, rotated.
        let rotated = arg(i, 0)?;
        let SubOp::RopeRotate { .. } = ops[rotated].op else {
            return None;
        };
        let query_row = seen(arg(rotated, 0)?)?;
        let (embed, window) = (seen(arg(query_row, 0)?)?, seen(arg(query_row, 1)?)?);
        let (
            SubOp::Concat { left, right },
            SubOp::HeadMatmul {
                heads,
                k: unrotated,
                n,
                weight: embed_weight,
            },
            SubOp::SliceCols { offset, cols },
        ) = (&ops[query_row].op, &ops[embed].op, &ops[window].op)
        else {
            return None;
        };
        let query = seen(arg(embed, 0)?)?;
        let h = heads.get();
        // The window is a head's lanes past its un-rotated ones, of each whole head of the query.
        let heads_view = arg(window, 0)?;
        let whole_heads = matches!(ops[heads_view].op, SubOp::Reshape { cols, .. }
            if cols == *unrotated + rot.width().get());
        let shaped = whole_heads
            && seen(heads_view)? == query
            && *offset == *unrotated
            && (*left, *right) == (key_values.get(), rot.width().get())
            && *cols == rot.width().get()
            && rot.start().get() == key_values.get()
            && *n == h * key_values.get()
            && class.q_heads().get() == h
            // Every head decompresses the one key row (one group of every head): the
            // decompressions read it at stride 0.
            && class.gqa().get() == h;
        // The key row: the attention's values, then its rot window.
        let value_rows = arg(i, 4)?;
        let writer = arg(i, 3)?;
        let SubOp::RopeAppend { .. } = ops[writer].op else {
            return None;
        };
        let key_row = seen(arg(writer, 0)?)?;
        let keyed = matches!(ops[key_row].op, SubOp::Concat { left, right }
            if (left, right) == (key_values.get(), rot.width().get()))
            && seen(arg(key_row, 0)?)? == seen(value_rows)?;
        // The output: a per-head matmul of the value lanes, the attention's sole reader.
        let mut readers = (0..ops.len()).flat_map(|j| {
            (ops[j].inputs.iter())
                .filter(|a| **a == InputRef::Op(i))
                .map(move |_| j)
        });
        let (Some(unembed), None) = (readers.next(), readers.next()) else {
            return None;
        };
        let SubOp::HeadMatmul {
            heads: out_heads,
            k,
            n: out,
            weight: unembed_weight,
        } = ops[unembed].op
        else {
            return None;
        };
        let projected = out_heads == *heads
            && k == key_values.get()
            && arg(unembed, 0) == Some(i)
            && out.is_multiple_of(h);
        // The attention is the query's last reader: its command may write the query's rows.
        let spent = (i + 1..ops.len())
            .all(|j| (0..ops[j].inputs.len()).all(|k| arg(j, k).and_then(seen) != Some(query)));
        (shaped && keyed && projected && spent && *unrotated > 0).then(|| Self {
            widths: OwnRowsWidths {
                heads: *heads,
                key_values,
                unrotated: UnrotatedLanes::new(*unrotated),
                rot: RotDim::new(rot.width().get()),
                value: ValueDim::new(out / h),
                pairing: rope.pairing(),
            },
            query,
            embed,
            unembed,
            embed_weight: *embed_weight,
            unembed_weight,
        })
    }

    /// Whether attending to `rows` causal rows of one step through their decompressions takes
    /// fewer multiply-adds than attending to their key rows. A (query, key) pair of a head costs
    /// `2 * key_values + rot` over the key rows (its score over the whole row, its value over the
    /// value lanes) and `unrotated + rot + value` decompressed; a key's decompression costs
    /// `key_values * (unrotated + value)` a head, once. Over the step's `rows * (rows + 1) / 2` pairs
    /// the saving passes the decompression where
    /// `(rows + 1) * (2 * key_values - unrotated - value) > 2 * key_values * (unrotated + value)`.
    pub const fn pays(&self, rows: StepRows) -> bool {
        let rows = rows.get();
        let w = self.widths;
        let (key_values, split) = (
            w.key_values.get() as u64,
            (w.unrotated.get() + w.value.get()) as u64,
        );
        2 * key_values > split
            && (rows as u64 + 1) * (2 * key_values - split) > 2 * key_values * split
    }

    /// The widths it decompresses at.
    pub const fn widths(&self) -> OwnRowsWidths {
        self.widths
    }
}

/// A band of matmul output widths one [`FoldPattern::SiblingMatmuls`] command takes together: the
/// widths that are a multiple of `multiple` and at most `max`. A width is in the first band of a
/// table it fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColsBand {
    pub multiple: u32,
    pub max: u32,
}

/// The stages a routing fold's scores may pass through after the gather.
pub const ROUTE_TAIL_STAGES: usize = 4;

/// The bakes a [`FoldPattern::RoutedExperts`] fold runs in: a target's declared facts, the same
/// bands its own expert-grouping rule uses. Through `rows_through` rows the expert command routes
/// each of its rows itself, from the logits — its pairs run apart, each knowing its own row's
/// picks only. A bake that groups its pairs by expert is refused whatever its rows: its sorted
/// copy of the rows is made from every row's picks, which the routing command must write first.
#[derive(Clone, Debug)]
pub struct RoutedBands {
    /// The rows through which the expert command routes each row itself: the verify-sized
    /// buckets, whose few (row, pick) pairs each routed threadgroup re-derives cheaply. Past
    /// them the pairs are many enough that the routing command's one dispatch is the cheaper
    /// form.
    pub rows_through: u32,
    /// The (row, pick) pairs from which a bake may group a `grouped_bundles` bundle's pairs.
    pub grouped_pairs: u32,
    /// The bundles whose pairs a bake may group.
    pub grouped_bundles: &'static [ExpertBundle],
    /// The pairs per expert at which a bake sorts a groupable bundle's pairs (its exclusive
    /// upper half tiles them instead): the sorted band, `[start, end)`.
    pub sorted_per_expert: std::ops::Range<f32>,
    /// The pairs per expert from which a bake tiles a groupable bundle's pairs instead.
    pub grouped_per_expert: f32,
    /// The rows of the widest verify-sized bucket: from a lane's verify (`lane_rows`) through
    /// them, a bake sorts a groupable bundle's pairs at any density, as a decode plan of lanes ×
    /// a lane's rows groups every route by expert.
    pub decode_rows: u32,
    /// A verify lane's rows, the narrowest bucket a decode plan groups at.
    pub lane_rows: u32,
}

impl RoutedBands {
    /// Whether a bake of `rows` tokens over `experts`, each row picking `k`, runs `bundle`'s
    /// (row, pick) pairs grouped by expert — sorted or tiled, through a copy of the rows the
    /// routing must exist to make.
    pub fn groups_pairs(
        &self,
        rows: u32,
        experts: NumExperts,
        k: TopK,
        bundle: ExpertBundle,
    ) -> bool {
        let pairs = rows.saturating_mul(k.get());
        let per_expert = pairs as f32 / experts.get() as f32;
        self.grouped_bundles.contains(&bundle)
            && pairs >= self.grouped_pairs
            && ((rows >= self.lane_rows && rows <= self.decode_rows)
                || self.sorted_per_expert.contains(&per_expert)
                || per_expert >= self.grouped_per_expert)
    }
}

/// A step that normalizes a norm's input as it loads it ([`FoldPattern::NormedMatvecs`]).
#[derive(Clone, Copy, Debug)]
pub enum NormReader {
    /// A matvec of `kind`, its weight one a row of `weights` accepts. `None` — a kind that
    /// carries none, a router's logits — takes the norm on every row count; one of weights takes
    /// it only while [`ModelFoldFacts::matvec_norms`] says so.
    Matvec {
        kind: SubOpKind,
        weights: Option<&'static [Row]>,
    },
    /// An expert `sort` at fewer than `gathered_below` (row, pick) pairs: the target's expert
    /// steps read each row through it by its picks, with no sorted copy, and normalize the row as
    /// they load it.
    Gathered {
        sort: SubOpKind,
        gathered_below: u32,
    },
}

impl<K> FoldPattern<K> {
    /// The kind of step the pattern is matched at.
    const fn driver(&self) -> SubOpKind {
        match self {
            Self::Sibling { driver, .. } => *driver,
            Self::CentredNorm { norm, .. } | Self::ResidualNorm { norm, .. } => *norm,
            Self::Gated { mul, .. } => *mul,
            Self::NormedRope { rope, .. } => *rope,
            Self::NormAddScale { scale, .. } => *scale,
            Self::NormAdd { add, .. } => *add,
            Self::ExpertActivation { act, .. } => *act,
            Self::ExpertCombined { combine, .. } => *combine,
            Self::Route { top_k, .. } => *top_k,
            Self::Encoded { writer, .. } => *writer,
            Self::NormedMatvecs { norm, .. } => *norm,
            Self::RoutedExperts { top_k, .. } => *top_k,
            Self::MatvecEpilogue { anchor, .. } => *anchor,
            Self::RopedAttention { attention, .. } => *attention,
            Self::DecompressedOwnRows { .. } => SubOpKind::AttnDecode,
            Self::ConcatParts { .. } => SubOpKind::Concat,
            Self::SiblingMatmuls { matmul, .. } => *matmul,
        }
    }
}

/// A target's fusions, as declared data.
pub struct FusionTable<K: 'static> {
    /// Operands that are not consumer edges.
    pub counted: &'static [CountedOperands],
    /// The patterns, sweep by sweep; within a sweep, in the order they are tried at a step.
    pub sweeps: &'static [&'static [FoldPattern<K>]],
    /// What is left of the row-wise steps after the sweeps, grouped into programs.
    pub rows: Option<RowFold<K>>,
}

/// The steps in one row program, at most.
pub const ROW_PROGRAM_STEPS: usize = 8;

/// Row programs: a group of row-wise steps over one width, connected by their dataflow, that a
/// target runs as one command — every step the sweeps left free. Groups grow back from the last
/// free step on the tape: a producer joins when every step reading it is in the group or comes
/// after the group's last step (its buffer is then one the command writes). The last step drives
/// the command; a member others read outside the group is its epilogue, every other member is
/// absorbed.
#[derive(Clone, Copy, Debug)]
pub struct RowFold<K: 'static> {
    /// The sweeps that run before it; only on a model whose rows are grouped
    /// ([`ModelFoldFacts::row_programs`]).
    pub after_sweep: usize,
    pub kinds: &'static [SubOpKind],
    /// At most this many steps (up to [`ROW_PROGRAM_STEPS`]), activation rows read from outside,
    /// and buffers written.
    pub steps: usize,
    pub inputs: usize,
    pub outputs: usize,
    pub kernel: K,
}

/// Facts about one model the patterns read — data the caller derives, never code in the pass.
#[derive(Clone, Copy, Debug)]
pub struct ModelFoldFacts {
    /// A gated activation's gate and up projections fold into its command.
    pub fold_projections: bool,
    /// The matvecs take their rows' bias, scale and residual add
    /// ([`FoldPattern::MatvecEpilogue`]). Their input's norm ([`FoldPattern::NormedMatvecs`])
    /// needs [`Self::matvec_norms`] as well.
    pub matvec_ends: bool,
    /// The matvecs that carry weights take their input's norm
    /// ([`FoldPattern::NormedMatvecs`]). A router's weightless logits and the gathered experts
    /// take it whenever `matvec_ends` holds, whatever this is: the one-row kernel re-loads the
    /// norm's gain per row, so past the first row the fold trades a dispatch for L2 traffic.
    pub matvec_norms: bool,
    /// The free row-wise steps group into row programs ([`RowFold`]).
    pub row_programs: bool,
    /// Every row's final hidden state is read after the forward ran (an MTP head's next input):
    /// like the result, its op is an output no fold may leave unwritten.
    pub hidden_out: bool,
}

/// What a fused command computes beyond its driver step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedShape {
    Sibling {
        sibling: SlotId,
    },
    CentredNorm {
        sub: SlotId,
        mean: SlotId,
        bias: Option<SlotId>,
    },
    ResidualNorm {
        add: SlotId,
    },
    Gated {
        activation: SlotId,
        gate: Option<SlotId>,
        up: Option<SlotId>,
    },
    /// `q`/`k`/`v` are the raw operands the rope works on in place; the gains are the peeled gain
    /// norms' weight operands.
    NormedRope {
        q: SlotId,
        k: SlotId,
        v: SlotId,
        q_gain: Option<StepOperand>,
        k_gain: Option<StepOperand>,
    },
    /// The norm's input and gain, and the add's other operand.
    NormAdd {
        norm: SlotId,
        delta: StepOperand,
        residual: StepOperand,
        gain: StepOperand,
    },
    /// `residual` is the add's other operand.
    NormAddScale {
        add: SlotId,
        norm: SlotId,
        delta: SlotId,
        residual: StepOperand,
        gain: StepOperand,
        scale: StepOperand,
    },
    ExpertGated {
        gate: SlotId,
        up: SlotId,
    },
    ExpertUngated {
        up: SlotId,
    },
    ExpertCombined {
        unsort: SlotId,
        down: SlotId,
    },
    /// `tail[s]` is the step of tail stage `s`, if the scores pass through one.
    Route {
        sort: SlotId,
        pre: Option<SlotId>,
        gather: SlotId,
        tail: [Option<SlotId>; ROUTE_TAIL_STAGES],
    },
    /// The writer's K and V encodes; the command is the writer's earlier fold's, extended.
    Encoded {
        k: SlotId,
        v: SlotId,
    },
    /// The norm this matmul's input passes through: the command reads the norm's input and gain.
    NormedMatvec {
        norm: SlotId,
    },
    /// The routing the command computes itself, storing its picks and scores: the `top_k` step's
    /// [`FusedShape::Route`] fold.
    Routed {
        top_k: SlotId,
    },
    /// The KV writer the attention runs: its command is the writer's folds' last, which the
    /// attention's absorbs.
    RopedAttention {
        writer: SlotId,
    },
    /// A row program's steps, in tape order, the driver last.
    RowProgram {
        steps: [Option<SlotId>; ROW_PROGRAM_STEPS],
    },
    /// The chain this anchor's rows pass through, each step there: its bias, its scale, its gate
    /// scale (with its `shared` and `g` operands), and the residual add (with the add's other
    /// operand). The command writes the chain's last buffer.
    MatvecEpilogue {
        bias: Option<SlotId>,
        scale: Option<SlotId>,
        gate_scale: Option<(SlotId, [StepOperand; 2])>,
        add: Option<(SlotId, StepOperand)>,
    },
    /// The sibling matmuls the driving matmul's command also computes, in source-op order: each
    /// writes its own buffer, as the driver's epilogue.
    SiblingMatmuls {
        slots: [Option<SlotId>; SIBLING_MATMULS],
    },
    /// The attention's decompressed own rows: the `query` its command reads beside its
    /// operands, its last use (the per-head matmul `embed`'s input, whose leading lanes it reads
    /// and whose rot windows it may write; both decompressions read its values operand), the
    /// `embed`ding whose weight decompresses the keys (its own command), the output `unembed`ding
    /// whose weight decompresses the values, its epilogue, the widths and the rows of the target's
    /// tables it runs at.
    DecompressedOwnRows {
        query: SlotId,
        embed: SlotId,
        unembed: SlotId,
        widths: OwnRowsWidths,
        taken: OwnRowsTaken,
    },
    /// The concat's two parts, each as it lands in its column window.
    ConcatParts {
        parts: [ConcatPart; 2],
    },
}

/// How one part of a [`FusedShape::ConcatParts`] concat reaches its column window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConcatPart {
    /// Copied from the concat's operand.
    Copied,
    /// Copied from the row the column window `slice` (folded) takes.
    Sliced { slice: SlotId },
    /// Written by per-head matmul `by` (folded with the per-head view between them), each head
    /// into its row's window.
    Written { by: SlotId },
    /// Written by norm `norm`, each row into its window; it reads its rows through the column
    /// window `read` (folded) when its input is one.
    Normed { norm: SlotId, read: Option<SlotId> },
    /// The rot window of rope `by`, the concat's sole reader: the rope copies it from the row the
    /// column window `slice` (folded into the rope) takes, rotated. The concat's command leaves
    /// it.
    Rotated { slice: SlotId, by: SlotId },
}

/// The sibling matmuls one [`FusedShape::SiblingMatmuls`] fold takes beside its driver, at most.
pub const SIBLING_MATMULS: usize = 3;

/// A fold a step drives: the fused command it becomes, and what that command computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fusion<K> {
    pub kernel: K,
    pub shape: FusedShape,
}

/// How a step lowers under the folds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepRole<'a, K> {
    /// On its own.
    Kept,
    /// Inside `into`'s fused command; its output never materialises.
    Absorbed { into: SlotId },
    /// By `of`'s fused command, which writes this step's buffer.
    Epilogue { of: SlotId },
    /// As this fused command.
    Drives(&'a Fusion<K>),
}

/// The fold decisions for every step of an unrolled tape, keyed on the slot each step writes.
#[derive(Clone, Debug)]
pub struct TapeFolds<K> {
    absorbed: BTreeMap<SlotId, SlotId>,
    epilogue: BTreeMap<SlotId, SlotId>,
    /// `windows[a] = o`: step `a`'s output is a column window of step `o`'s buffer.
    windows: BTreeMap<SlotId, SlotId>,
    /// Per driver, the folds it drives in the order they were applied; the last is its command.
    fusions: BTreeMap<SlotId, Vec<Fusion<K>>>,
    /// `absorbed`, by source op.
    absorbed_ops: Vec<(usize, usize)>,
    /// The epilogues [`TapeFolds::role`] lowers as epilogues, by source op.
    epilogue_ops: Vec<(usize, usize)>,
}

impl<K> TapeFolds<K> {
    /// How the step writing `step` lowers.
    pub fn role(&self, step: SlotId) -> StepRole<'_, K> {
        if let Some(into) = self.absorbed.get(&step) {
            return StepRole::Absorbed { into: *into };
        }
        if let Some(of) = self.epilogue.get(&step)
            && !self.absorbed.contains_key(of)
        {
            return StepRole::Epilogue { of: *of };
        }
        match self.fusions.get(&step).and_then(|f| f.last()) {
            Some(f) => StepRole::Drives(f),
            None => StepRole::Kept,
        }
    }

    /// Every fold `driver` drives, in the order they were applied.
    pub fn driven(&self, driver: SlotId) -> &[Fusion<K>] {
        self.fusions.get(&driver).map_or(&[], Vec::as_slice)
    }

    /// Every absorbed step, with the step whose fused command computes it.
    pub fn absorbed(&self) -> impl Iterator<Item = (SlotId, SlotId)> + '_ {
        self.absorbed.iter().map(|(a, w)| (*a, *w))
    }

    /// Every absorbed step's source op, with the source op of the step whose fused command
    /// computes it.
    pub fn absorbed_ops(&self) -> &[(usize, usize)] {
        &self.absorbed_ops
    }

    /// Every step a fold's command writes as its epilogue, by source op, with the source op of the
    /// step driving that command.
    pub fn epilogue_ops(&self) -> &[(usize, usize)] {
        &self.epilogue_ops
    }

    /// Every fold, with the step driving it: by driver, then in the order they were applied.
    pub fn fusions(&self) -> impl Iterator<Item = (SlotId, &Fusion<K>)> {
        self.fusions
            .iter()
            .flat_map(|(d, fs)| fs.iter().map(move |f| (*d, f)))
    }

    /// The folds as the colourer reads them.
    pub fn fold_facts(&self) -> FoldFacts {
        FoldFacts {
            absorbed: self.absorbed.clone(),
            epilogue: self.epilogue.clone(),
            windows: self.windows.clone(),
            normed_rope: self
                .fusions()
                .filter(|(_, f)| matches!(f.shape, FusedShape::NormedRope { .. }))
                .map(|(d, _)| d)
                .collect(),
            reads: (self.fusions())
                .filter_map(|(d, f)| match f.shape {
                    FusedShape::DecompressedOwnRows { query, .. } => Some((d, vec![query])),
                    _ => None,
                })
                .collect(),
        }
    }
}

/// A source op's index in the `LoweringInput` the graph was lowered from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceOpIx(u32);

impl std::fmt::Display for SourceOpIx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "source op {}", self.0)
    }
}

/// Why a tape could not be folded.
#[derive(Clone, Debug)]
pub enum FoldError {
    /// The tape could not be read as steps.
    Tape(TapeReadError),
    /// No step computes this source op, so no decision can be keyed on it.
    Unstepped { at: SourceOpIx, op: &'static str },
    /// Two steps compute one source op; one decision cannot key on both.
    SeveralSteps {
        op: &'static str,
        first: StepPos,
        second: StepPos,
    },
    /// A step lacks the operand a pattern reads there.
    MissingOperand {
        step: StepPos,
        op: &'static str,
        operand: OperandIx,
    },
}

impl std::fmt::Display for FoldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tape(e) => write!(f, "{e}"),
            Self::Unstepped { at, op } => write!(f, "{at} ({op}) is computed by no step"),
            Self::SeveralSteps { op, first, second } => {
                write!(f, "{first} and {second} both compute one {op}")
            }
            Self::MissingOperand { step, op, operand } => {
                write!(f, "{step} ({op}) has no operand {operand}")
            }
        }
    }
}

/// How many of op `op`'s leading operands it reads: a KV writer whose class keeps its values in
/// its key rows (no value store) reads no values operand, nor any after it.
fn read_operands(op: &SubOp) -> usize {
    let (SubOp::RopeAppend {
        attention, attn, ..
    }
    | SubOp::KvAppend {
        attention, attn, ..
    }) = op
    else {
        return usize::MAX;
    };
    match attention.class(attn.class()).values().store_lanes() {
        Some(_) => usize::MAX,
        None => usize::from(crate::kv_codec::WriterOperands::of(op).values()),
    }
}

/// Fold the unrolled `tape` of `graph` under a target's `table` and one model's `model` facts.
///
/// `lowered` carries the op list `graph` was lowered from (the table is keyed on its ops), the
/// source bindings (a weight operand is one bound to a weight), and each op's canonical tile — the
/// node order a matcher over the canonical graph meets candidates in.
pub fn fold_tape<K: Copy + PartialEq>(
    graph: &SubtileIR,
    tape: &SubtileTape,
    lowered: &LoweredDecode,
    table: &FusionTable<K>,
    model: ModelFoldFacts,
) -> Result<TapeFolds<K>, FoldError> {
    let ops = Ops::read(graph, tape, lowered)?;
    let n = ops.slot.len();
    let mut consumers = vec![0usize; n];
    for (j, args) in ops.args.iter().enumerate() {
        let kind = ops.kind(j);
        let counted = table
            .counted
            .iter()
            .find(|c| c.kind == kind)
            .map_or(args.len(), |c| c.before.index().min(args.len()))
            .min(read_operands(ops.op(j)));
        for a in &args[..counted] {
            if let Arg::Op(q) = a {
                consumers[*q] += 1;
            }
        }
    }
    // The ops read after the forward ran: its result, and its final hidden state when exported.
    let hidden = lowered.input.hidden().filter(|_| model.hidden_out);
    let observed: Vec<usize> = std::iter::once(lowered.input.result)
        .chain(hidden)
        .filter(|&o| o < n)
        .collect();
    for &o in &observed {
        consumers[o] += 1;
    }
    let mut folder = Folder {
        ops,
        consumers,
        observed,
        model,
        absorbed: vec![None; n],
        epilogue: vec![None; n],
        window_of: vec![None; n],
        fusions: (0..n).map(|_| Vec::new()).collect(),
    };
    for (k, sweep) in table.sweeps.iter().enumerate() {
        if let Some(rows) = &table.rows
            && rows.after_sweep == k
            && model.row_programs
        {
            folder.row_programs(rows);
        }
        for i in 0..n {
            let kind = folder.ops.kind(i);
            for pattern in sweep.iter().filter(|p| p.driver() == kind) {
                folder.apply(pattern, i)?;
            }
        }
    }
    if let Some(rows) = &table.rows
        && rows.after_sweep >= table.sweeps.len()
        && model.row_programs
    {
        folder.row_programs(rows);
    }
    Ok(folder.finish())
}

/// A source op's operand, as the tape reads it.
#[derive(Clone, Copy)]
enum Arg {
    Op(usize),
    Source(TensorId),
}

/// The unrolled tape indexed by source op: each source op is computed by exactly one step.
struct Ops<'a> {
    lowered: &'a LoweredDecode,
    /// Each source op's step's node op.
    ops: Vec<&'a SubOp>,
    pos: Vec<StepPos>,
    slot: Vec<SlotId>,
    args: Vec<Vec<Arg>>,
    /// Each source op's output width, and the rows it runs over.
    cols: Vec<u32>,
    rows: Vec<u32>,
}

impl<'a> Ops<'a> {
    fn read(
        graph: &'a SubtileIR,
        tape: &SubtileTape,
        lowered: &'a LoweredDecode,
    ) -> Result<Self, FoldError> {
        let steps = read_steps(graph, tape).map_err(FoldError::Tape)?;
        let mut at: Vec<Option<usize>> = vec![None; lowered.input.ops.len()];
        for (p, s) in steps.iter().enumerate() {
            if let Some(q) = at[s.source_op].replace(p) {
                return Err(FoldError::SeveralSteps {
                    op: s.op.name(),
                    first: StepPos(q as u32),
                    second: StepPos(p as u32),
                });
            }
        }
        let at = at
            .into_iter()
            .enumerate()
            .map(|(j, p)| {
                p.ok_or(FoldError::Unstepped {
                    at: SourceOpIx(j as u32),
                    op: lowered.input.ops[j].op.name(),
                })
            })
            .collect::<Result<Vec<usize>, _>>()?;
        let args = at
            .iter()
            .map(|&p| {
                steps[p]
                    .operands
                    .iter()
                    .map(|o| match o {
                        Operand::Step(q) => Arg::Op(steps[*q].source_op),
                        Operand::Source(t) => Arg::Source(*t),
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            lowered,
            ops: at.iter().map(|&p| steps[p].op).collect(),
            pos: at.iter().map(|&p| StepPos(p as u32)).collect(),
            slot: at.iter().map(|&p| steps[p].writes).collect(),
            args,
            cols: (0..at.len())
                .map(|j| graph.shape(graph.op_output[j]).cols.len())
                .collect(),
            rows: lowered.input.ops.iter().map(|o| o.m.len()).collect(),
        })
    }

    fn op(&self, j: usize) -> &'a SubOp {
        self.ops[j]
    }

    fn kind(&self, j: usize) -> SubOpKind {
        self.op(j).kind()
    }

    /// Operand `k` of `j`, which the pattern reading it requires.
    fn arg(&self, j: usize, k: u8) -> Result<Arg, FoldError> {
        self.args[j]
            .get(k as usize)
            .copied()
            .ok_or(FoldError::MissingOperand {
                step: self.pos[j],
                op: self.op(j).name(),
                operand: OperandIx(k),
            })
    }

    /// The op producing operand `k` of `j`, when a step produces it.
    fn in_op(&self, j: usize, k: u8) -> Result<Option<usize>, FoldError> {
        Ok(match self.arg(j, k)? {
            Arg::Op(q) => Some(q),
            Arg::Source(_) => None,
        })
    }

    /// The op producing `j`'s operand 0, if `j` has one and a step produces it.
    fn first_op(&self, j: usize) -> Option<usize> {
        match self.args[j].first() {
            Some(Arg::Op(q)) => Some(*q),
            _ => None,
        }
    }

    /// `j`'s first operand bound to a weight.
    fn weight_operand(&self, j: usize) -> Option<StepOperand> {
        self.args[j]
            .iter()
            .position(|a| {
                matches!(a, Arg::Source(t) if matches!(
                    self.lowered.bindings().get(t.index()),
                    Some(SourceBinding::Weight { .. } | SourceBinding::WeightScale { .. })
                ))
            })
            .map(|k| self.operand(j, k as u8))
    }

    fn operand(&self, j: usize, k: u8) -> StepOperand {
        StepOperand {
            step: self.slot[j],
            operand: OperandIx(k),
        }
    }

    /// Where `j` sits in the canonical graph's node order; an op with no canonical tile sorts last.
    fn canonical_rank(&self, j: usize) -> u32 {
        self.lowered.op_tiles[j].map_or(u32::MAX, |(tile, _)| tile)
    }
}

/// A view that keeps the row count — the reshape back from per-head rows.
fn row_preserving_view(op: &SubOp) -> bool {
    matches!(op, SubOp::Reshape { rows, .. } if rows.preserves_rows())
}

/// A dry-run peel of a rope operand chain: where it ends, the gain it passed, what it would fold.
struct Peeled {
    raw: usize,
    gain: Option<StepOperand>,
    folded: Vec<usize>,
}

/// The rope reading a concat alone ([`Folder::rope_reading`]): its op, and the rot window of the
/// class it ropes.
struct RopeReading {
    rope: usize,
    rot: RotWindow,
}

/// The decisions so far, by source op.
struct Folder<'a, K> {
    ops: Ops<'a>,
    consumers: Vec<usize>,
    /// The ops read after the forward ran ([`fold_tape`]).
    observed: Vec<usize>,
    model: ModelFoldFacts,
    absorbed: Vec<Option<usize>>,
    epilogue: Vec<Option<usize>>,
    /// `window_of[a] = o`: `a`'s output is a column window of `o`'s buffer.
    window_of: Vec<Option<usize>>,
    fusions: Vec<Vec<Fusion<K>>>,
}

impl<K: Copy + PartialEq> Folder<'_, K> {
    fn apply(&mut self, pattern: &FoldPattern<K>, i: usize) -> Result<(), FoldError> {
        match *pattern {
            FoldPattern::Sibling {
                sibling, kernel, ..
            } => {
                self.sibling(i, sibling, kernel);
                Ok(())
            }
            FoldPattern::CentredNorm {
                sub,
                mean,
                bias,
                kernel,
                biased,
                ..
            } => self.centred_norm(i, [sub, mean, bias], kernel, biased),
            FoldPattern::ResidualNorm {
                norm, add, kernel, ..
            } => {
                self.residual_norm(i, norm, add, kernel);
                Ok(())
            }
            FoldPattern::Gated { activations, .. } => self.gated(i, activations),
            FoldPattern::NormedRope {
                gain_norm,
                unit_norm,
                kernel,
                ..
            } => self.normed_rope(i, gain_norm, unit_norm, kernel),
            FoldPattern::NormAddScale {
                add, norm, kernel, ..
            } => self.norm_add_scale(i, add, norm, kernel),
            FoldPattern::NormAdd { norm, kernel, .. } => self.norm_add(i, norm, kernel),
            FoldPattern::ExpertActivation { matmul, kernel, .. } => {
                let first = self.sole_producer(i, 0, matmul)?;
                if self.ops.args[i].len() == 1 {
                    if let Some(u) = first {
                        let up = self.ops.slot[u];
                        self.absorb(i, &[u], kernel, FusedShape::ExpertUngated { up });
                    }
                    return Ok(());
                }
                let up = self.sole_producer(i, 1, matmul)?;
                if let (Some(g), Some(u)) = (first, up) {
                    let (gate, up) = (self.ops.slot[g], self.ops.slot[u]);
                    self.absorb(i, &[g, u], kernel, FusedShape::ExpertGated { gate, up });
                }
                Ok(())
            }
            FoldPattern::ExpertCombined {
                unsort,
                matmul,
                kernel,
                ..
            } => {
                let Some(un) = self.sole_producer(i, 0, unsort)? else {
                    return Ok(());
                };
                if let Some(d) = self.sole_producer(un, 0, matmul)? {
                    let (unsort, down) = (self.ops.slot[un], self.ops.slot[d]);
                    self.absorb(
                        i,
                        &[un, d],
                        kernel,
                        FusedShape::ExpertCombined { unsort, down },
                    );
                }
                Ok(())
            }
            FoldPattern::Route {
                sort,
                pre,
                gather,
                tail,
                kernel,
                ..
            } => self.route(i, sort, pre, gather, tail, kernel),
            FoldPattern::Encoded { encode, kernel, .. } => {
                self.encoded(i, encode, kernel);
                Ok(())
            }
            FoldPattern::NormedMatvecs {
                readers, kernel, ..
            } => self.normed_matvecs(i, readers, kernel),
            FoldPattern::RoutedExperts {
                sort,
                bands,
                kernel,
                ..
            } => {
                self.routed_experts(i, sort, bands, kernel);
                Ok(())
            }
            FoldPattern::MatvecEpilogue {
                anchor,
                weights,
                bias,
                scale,
                gate_scale,
                add,
                gated,
                kernel,
            } => self.matvec_epilogue(
                i,
                (anchor, weights),
                [bias, scale, gate_scale],
                add,
                gated,
                kernel,
            ),
            FoldPattern::RopedAttention {
                rope,
                writers,
                values,
                kernel,
                ..
            } => self.roped_attention(i, rope, (writers, values), kernel),
            FoldPattern::DecompressedOwnRows { form, kernel } => {
                self.decompressed_own_rows(i, form, kernel);
                Ok(())
            }
            FoldPattern::ConcatParts { kernel } => self.concat_parts(i, kernel),
            FoldPattern::SiblingMatmuls {
                matmul,
                weights,
                max,
                bands,
                gated,
                kernel,
            } => {
                self.sibling_matmuls(i, (matmul, weights, max), (bands, gated), kernel);
                Ok(())
            }
        }
    }

    /// Key-window attention `i` attending to its own rows through their decompressions
    /// ([`FoldPattern::DecompressedOwnRows`]).
    fn decompressed_own_rows(&mut self, i: usize, form: OwnRowsForm, kernel: K) {
        let rows = self.ops.rows[i];
        let Some(d) = Decompression::of(&self.ops.lowered.input.ops, i)
            .filter(|d| form.decompresses(d, StepRows::new(rows)))
        else {
            return;
        };
        let u = d.unembed;
        if self.absorbed[u].is_some() || self.epilogue[u].is_some() {
            return;
        }
        let Some(taken) = form.takes(&d) else {
            return;
        };
        let shape = FusedShape::DecompressedOwnRows {
            query: self.ops.slot[d.query],
            embed: self.ops.slot[d.embed],
            unembed: self.ops.slot[u],
            widths: d.widths,
            taken,
        };
        self.epilogue[u] = Some(i);
        self.record(i, kernel, shape);
    }

    /// Concat `i`'s parts landing in place ([`FoldPattern::ConcatParts`]).
    fn concat_parts(&mut self, i: usize, kernel: K) -> Result<(), FoldError> {
        let SubOp::Concat { left, right } = *self.ops.op(i) else {
            return Ok(());
        };
        let single = |j: usize| self.absorbed[j].is_none() && self.consumers[j] == 1;
        let slice = |j: usize| matches!(self.ops.op(j), SubOp::SliceCols { .. });
        let rope = self.rope_reading(i)?;
        let mut parts = [ConcatPart::Copied; 2];
        // What the concat's command computes; what lands in the concat's windows; the column
        // windows read in place, each a window of the row it takes; the windows a rope copies in.
        let (mut folded, mut windows, mut reads, mut rotated) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (k, (at, cols)) in [(0u8, (0, left)), (1, (left, right))] {
            let Some(p) = self.ops.in_op(i, k)?.filter(|p| single(*p)) else {
                continue;
            };
            match *self.ops.op(p) {
                SubOp::SliceCols { .. } => match rope {
                    Some(RopeReading { rope: r, rot })
                        if (rot.start().get(), rot.width().get()) == (at, cols) =>
                    {
                        parts[usize::from(k)] = ConcatPart::Rotated {
                            slice: self.ops.slot[p],
                            by: self.ops.slot[r],
                        };
                        rotated.push((p, r));
                        windows.push(p);
                    }
                    _ => {
                        parts[usize::from(k)] = ConcatPart::Sliced {
                            slice: self.ops.slot[p],
                        };
                        folded.push(p);
                        windows.push(p);
                    }
                },
                SubOp::RmsNorm { .. } => {
                    let read = self.ops.in_op(p, 0)?.filter(|s| single(*s) && slice(*s));
                    parts[usize::from(k)] = ConcatPart::Normed {
                        norm: self.ops.slot[p],
                        read: read.map(|s| self.ops.slot[s]),
                    };
                    folded.push(p);
                    windows.push(p);
                    if let Some(s) = read {
                        let taken = self.ops.in_op(s, 0)?;
                        folded.push(s);
                        reads.extend(taken.map(|t| (s, t)));
                    }
                }
                SubOp::Reshape {
                    rows: RowScale::Times(per),
                    ..
                } => {
                    let Some(m) = self.ops.in_op(p, 0)?.filter(|m| single(*m)) else {
                        continue;
                    };
                    if let SubOp::HeadMatmul { heads, n, .. } = *self.ops.op(m)
                        && heads.get() == per.get()
                        && n == heads.get() * cols
                    {
                        parts[usize::from(k)] = ConcatPart::Written {
                            by: self.ops.slot[m],
                        };
                        folded.extend([p, m]);
                        windows.push(m);
                    }
                }
                _ => {}
            }
        }
        if folded.is_empty() && rotated.is_empty() {
            return Ok(());
        }
        for (p, r) in rotated {
            self.absorbed[p] = Some(r);
        }
        for w in windows {
            self.window_of[w] = Some(i);
        }
        for (s, taken) in reads {
            self.window_of[s] = Some(taken);
        }
        self.absorb(i, &folded, kernel, FusedShape::ConcatParts { parts });
        Ok(())
    }

    /// The rope that alone reads concat `i` through views — a rotation (operand 0) whose class is
    /// the attention reading it alone, or a KV writer (operand 0) of its own class — and its
    /// class's rot window, when a row of the concat is one head.
    fn rope_reading(&self, i: usize) -> Result<Option<RopeReading>, FoldError> {
        let mut at = i;
        let reader = loop {
            let Some(r) = self.sole_reader(at) else {
                return Ok(None);
            };
            if self.ops.in_op(r, 0)? != Some(at) {
                return Ok(None);
            }
            match self.ops.op(r) {
                SubOp::Reshape { .. } => at = r,
                _ => break r,
            }
        };
        let (attention, class) = match *self.ops.op(reader) {
            SubOp::RopeAppend {
                attention, attn, ..
            } => (attention, attn.class()),
            SubOp::RopeRotate { .. } => {
                let attended = self.sole_reader(reader).map(|a| self.ops.op(a));
                let Some(&SubOp::AttnDecode {
                    attention, mask, ..
                }) = attended
                else {
                    return Ok(None);
                };
                (attention, mask.class())
            }
            _ => return Ok(None),
        };
        let SubOp::Concat { left, right } = *self.ops.op(i) else {
            return Ok(None);
        };
        // Only a pairing whose every pair lies in the rot window: the window is all it copies.
        use scratchy_ir::model_facts::RopePairing;
        let inside = (attention.rope()).is_some_and(|r| {
            matches!(
                r.pairing(),
                RopePairing::Interleaved | RopePairing::Standard
            )
        });
        let (class, rot) = (attention.class(class), attention.class(class).rot());
        Ok((inside && left + right == class.head_dim().get())
            .then_some(RopeReading { rope: reader, rot }))
    }

    /// One-row attention `i` absorbing the `rope` writer its query comes out of
    /// ([`FoldPattern::RopedAttention`]).
    fn roped_attention(
        &mut self,
        i: usize,
        rope: SubOpKind,
        (writers, values): (&[K], scratchy_ir::model_facts::ValuesAt),
        kernel: K,
    ) -> Result<(), FoldError> {
        let expansion = &self.ops.lowered.op_expansion;
        let at_decode = |j: usize| {
            expansion[j]
                .and_then(|x| x.guard)
                .is_none_or(|g| g.at_decode())
        };
        if self.ops.rows[i] != 1 || !at_decode(i) {
            return Ok(());
        }
        // The class's values sit where the fused kernel reads them (an attention of no class, the
        // int8 store's, reads its own V store).
        let sits = match self.ops.op(i) {
            SubOp::AttnDecode {
                attention, mask, ..
            } => attention.class(mask.class()).values().at() == values,
            _ => values == scratchy_ir::model_facts::ValuesAt::OwnStore,
        };
        if !sits {
            return Ok(());
        }
        let Some(q) = self.ops.in_op(i, 0)? else {
            return Ok(());
        };
        let w = match self.absorbed[q] {
            Some(w) if self.ops.kind(w) == rope => w,
            None if self.ops.kind(q) == rope => q,
            _ => return Ok(()),
        };
        let folds = &self.fusions[w];
        if self.absorbed[w].is_some()
            || folds.is_empty()
            || !folds.iter().all(|f| writers.contains(&f.kernel))
        {
            return Ok(());
        }
        // The writer's group: the writer and what its folds took.
        let group = |x: usize| x == w || self.absorbed[x] == Some(w);
        // A writer copying a rot window in from another row ([`ConcatPart::Rotated`]) is one the
        // fused attention does not run.
        let copies_in = (0..self.ops.slot.len()).any(|x| {
            self.ops.kind(x) == SubOpKind::SliceCols && self.absorbed[x].is_some_and(group)
        });
        if copies_in {
            return Ok(());
        }
        for j in (0..self.ops.slot.len()).filter(|&j| j != i && !group(j)) {
            let reads_group = self.ops.args[j]
                .iter()
                .any(|a| matches!(a, Arg::Op(x) if group(*x)));
            if reads_group && at_decode(j) {
                return Ok(());
            }
        }
        let writer = self.ops.slot[w];
        self.absorb(i, &[w], kernel, FusedShape::RopedAttention { writer });
        Ok(())
    }

    /// Matmul `i` and the other free `matmul`s at its scheme reading its operand 0 in its band, up
    /// to `max` in all, as one command ([`FoldPattern::SiblingMatmuls`]). `i` drives only when it is
    /// the first of them on the tape: the command runs there, before any sibling's reader.
    fn sibling_matmuls(
        &mut self,
        i: usize,
        (matmul, weights, max): (SubOpKind, &[Row], u8),
        (bands, gated): (&[ColsBand], &[SubOpKind]),
        kernel: K,
    ) {
        let ops = &self.ops;
        let n = ops.slot.len();
        let band = |j: usize| {
            (bands.iter())
                .position(|b| ops.cols[j].is_multiple_of(b.multiple) && ops.cols[j] <= b.max)
        };
        let read_gated = |j: usize| {
            (0..n).any(|c| {
                gated.contains(&ops.kind(c))
                    && ops.args[c]
                        .iter()
                        .any(|a| matches!(a, Arg::Op(q) if *q == j))
            })
        };
        // A group's members share the driver's scheme, one the command takes (each weight its
        // own tensors).
        let driver = match ops.op(i) {
            SubOp::MatmulTile { weight, .. } => *weight,
            _ => return,
        };
        if !weights.iter().any(|row| row.accepts(driver.scheme())) {
            return;
        }
        let free = |j: usize| {
            ops.kind(j) == matmul
                && matches!(ops.op(j), SubOp::MatmulTile { weight, .. } if *weight == driver)
                && self.absorbed[j].is_none()
                && self.epilogue[j].is_none()
                && self.fusions[j].is_empty()
                && !read_gated(j)
        };
        let (Some(input), Some(b)) = (ops.first_op(i), band(i)) else {
            return;
        };
        if !free(i) {
            return;
        }
        let mut group: Vec<usize> = (0..n)
            .filter(|&j| j != i && free(j) && ops.first_op(j) == Some(input) && band(j) == Some(b))
            .collect();
        group.sort_by_key(|&j| ops.pos[j]);
        if group.first().is_some_and(|&j| ops.pos[j] < ops.pos[i]) {
            return;
        }
        group.truncate(usize::from(max).saturating_sub(1).min(SIBLING_MATMULS));
        if group.is_empty() {
            return;
        }
        let mut slots = [None; SIBLING_MATMULS];
        for (slot, &j) in slots.iter_mut().zip(&group) {
            self.epilogue[j] = Some(i);
            *slot = Some(self.ops.slot[j]);
        }
        self.record(i, kernel, FusedShape::SiblingMatmuls { slots });
    }

    /// Every free row-wise step into row programs, from the tape's end ([`RowFold`]).
    fn row_programs(&mut self, rows: &RowFold<K>) {
        let n = self.ops.slot.len();
        let reads = |c: usize, p: usize| {
            self.ops.args[c]
                .iter()
                .any(|a| matches!(a, Arg::Op(q) if *q == p))
        };
        let readers: Vec<Vec<usize>> = (0..n)
            .map(|p| (0..n).filter(|&c| reads(c, p)).collect())
            .collect();
        let observed = self.observed.clone();
        // A step reading a graph source that is not a weight (the embedded rows) stays on its
        // own: a target places that source's buffer itself.
        let weight = |t: &TensorId| {
            matches!(
                self.ops.lowered.bindings().get(t.index()),
                Some(SourceBinding::Weight { .. } | SourceBinding::WeightScale { .. })
            )
        };
        let free = |f: &Self, j: usize| {
            rows.kinds.contains(&f.ops.kind(j))
                && f.absorbed[j].is_none()
                && f.epilogue[j].is_none()
                && f.fusions[j].is_empty()
                && f.ops.args[j].iter().all(|a| match a {
                    Arg::Op(_) => true,
                    Arg::Source(t) => weight(t),
                })
        };
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(self.ops.pos[j]));
        // Where a step's reads happen: where the command computing it runs — its own position, or
        // its driver's down a chain of absorptions.
        let read_at: Vec<StepPos> = (0..n)
            .map(|c| {
                let mut at = c;
                for _ in 0..n {
                    match self.absorbed[at].or(self.epilogue[at]) {
                        Some(w) if w != at => at = w,
                        _ => break,
                    }
                }
                self.ops.pos[at].max(self.ops.pos[c])
            })
            .collect();
        let mut taken = vec![false; n];
        let max = rows.steps.min(ROW_PROGRAM_STEPS);
        for &d in &order {
            if taken[d] || !free(self, d) {
                continue;
            }
            let at = self.ops.pos[d];
            let mut group = vec![d];
            let mut grew = true;
            while grew && group.len() < max {
                grew = false;
                let producers: Vec<usize> = group
                    .iter()
                    .flat_map(|&m| self.ops.args[m].iter())
                    .filter_map(|a| match a {
                        Arg::Op(q) => Some(*q),
                        Arg::Source(_) => None,
                    })
                    .collect();
                for p in producers {
                    let joins = !group.contains(&p)
                        && !taken[p]
                        && !observed.contains(&p)
                        && free(self, p)
                        && self.ops.cols[p] == self.ops.cols[d]
                        && self.ops.rows[p] == self.ops.rows[d]
                        && readers[p]
                            .iter()
                            .all(|&c| group.contains(&c) || read_at[c] > at);
                    if joins && group.len() < max {
                        group.push(p);
                        grew = true;
                    }
                }
            }
            group.sort_by_key(|&m| self.ops.pos[m]);
            // A member read outside the group (or after the forward) is a buffer the command writes.
            let written: Vec<bool> = group
                .iter()
                .map(|&m| observed.contains(&m) || readers[m].iter().any(|c| !group.contains(c)))
                .collect();
            // The activation rows it reads from outside: other steps'.
            let inputs: std::collections::BTreeSet<usize> = group
                .iter()
                .flat_map(|&m| self.ops.args[m].iter())
                .filter_map(|a| match a {
                    Arg::Op(q) if !group.contains(q) => Some(*q),
                    _ => None,
                })
                .collect();
            let outputs = written.iter().filter(|&&w| w).count();
            if group.len() < 2 || inputs.len() > rows.inputs || outputs > rows.outputs {
                continue;
            }
            let mut steps = [None; ROW_PROGRAM_STEPS];
            for (k, (&m, &w)) in group.iter().zip(&written).enumerate() {
                taken[m] = true;
                steps[k] = Some(self.ops.slot[m]);
                match (m == d, w) {
                    (true, _) => {}
                    (false, true) => self.epilogue[m] = Some(d),
                    (false, false) => self.absorbed[m] = Some(d),
                }
            }
            self.record(d, rows.kernel, FusedShape::RowProgram { steps });
        }
    }

    /// Whether `j` is a matmul whose weight a row of `weights` accepts.
    fn is_matvec(&self, j: usize, weights: &[Row]) -> bool {
        matches!(self.ops.op(j), SubOp::MatmulTile { weight, .. }
            if weights.iter().any(|row| row.accepts(weight.scheme())))
    }

    /// The one step reading `j`, when one step reads it once and nothing else does.
    fn sole_reader(&self, j: usize) -> Option<usize> {
        if self.consumers[j] != 1 {
            return None;
        }
        let ops = &self.ops;
        (0..ops.slot.len()).find(|&c| {
            ops.args[c]
                .iter()
                .any(|a| matches!(a, Arg::Op(q) if *q == j))
        })
    }

    /// Matmul `i`'s bias, scale and residual add, in that order, each read by the last alone.
    fn matvec_epilogue(
        &mut self,
        i: usize,
        (anchor, weights): (SubOpKind, Option<&[Row]>),
        [bias, scale, gate_scale]: [Option<SubOpKind>; 3],
        add: SubOpKind,
        gated: &[SubOpKind],
        kernel: K,
    ) -> Result<(), FoldError> {
        let anchors = match weights {
            Some(w) => self.is_matvec(i, w),
            None => self.ops.kind(i) == anchor,
        };
        // The matvec band bounds a matvec's ends; an anchor that is no matvec (an expert combine,
        // whose command stores each row itself) takes them at every bucket the pass folds.
        let bounded = weights.is_some() && !self.model.matvec_ends;
        if bounded || !anchors || self.absorbed[i].is_some() {
            return Ok(());
        }
        let free = |f: &Self, j: usize| {
            f.absorbed[j].is_none() && f.epilogue[j].is_none() && f.fusions[j].is_empty()
        };
        // An operand outside the chain: computed before the anchor, which reads it as it stores.
        let ready = |f: &Self, c: usize, k: u8| -> Result<bool, FoldError> {
            let r = f.ops.in_op(c, k)?;
            Ok(r.is_none_or(|r| f.ops.pos[r] < f.ops.pos[i]))
        };
        let (mut chain, mut cur) = (Vec::new(), i);
        let mut taken = [None; 2];
        for (stage, kind) in [bias, scale].into_iter().enumerate() {
            let Some(kind) = kind else {
                continue;
            };
            let Some(c) = self.sole_reader(cur) else {
                break;
            };
            if self.ops.kind(c) != kind || !free(self, c) || self.ops.first_op(c) != Some(cur) {
                continue;
            }
            (taken[stage], cur) = (Some(c), c);
            chain.push(c);
        }
        let mut gate = None;
        if let Some(kind) = gate_scale
            && let Some(c) = self.sole_reader(cur)
            && self.ops.kind(c) == kind
            && free(self, c)
            && self.ops.first_op(c) == Some(cur)
            && ready(self, c, 1)?
            && ready(self, c, 2)?
        {
            gate = Some((c, [self.ops.operand(c, 1), self.ops.operand(c, 2)]));
            cur = c;
            chain.push(c);
        }
        let mut residual = None;
        if let Some(c) = self.sole_reader(cur)
            && self.ops.kind(c) == add
            && free(self, c)
        {
            // The add writes over its operand 1 — the colour rule's accumulator —
            // and the epilogue's kernel adds its dot into THAT buffer, reading the
            // residual from it. So the chain must be the delta at operand 0, with
            // the residual the accumulator at operand 1: then the add's output
            // colour (operand 1's) IS the residual's, by construction. A chain in
            // the accumulator position (GLM's `routed + shared`, where the shared
            // matvec's rows are operand 1) must NOT absorb — `ready` alone does not
            // save it, the routed combine precedes the shared expert: the kernel
            // would add its dot into its own output buffer and the true residual —
            // the routed experts' whole contribution — would never be read.
            if self.ops.in_op(c, 0).ok().flatten() == Some(cur) && ready(self, c, 1)? {
                residual = Some((c, self.ops.operand(c, 1)));
                chain.push(c);
            }
        }
        let Some(&last) = chain.last() else {
            return Ok(());
        };
        if residual.is_none() {
            let ops = &self.ops;
            let gates = (0..ops.slot.len()).any(|c| {
                gated.contains(&ops.kind(c))
                    && ops.args[c]
                        .iter()
                        .any(|a| matches!(a, Arg::Op(q) if *q == last))
            });
            if gates {
                return Ok(());
            }
        }
        for &c in &chain[..chain.len() - 1] {
            self.absorbed[c] = Some(i);
        }
        self.epilogue[last] = Some(i);
        let slot = |j: usize| self.ops.slot[j];
        let shape = FusedShape::MatvecEpilogue {
            bias: taken[0].map(slot),
            scale: taken[1].map(slot),
            gate_scale: gate.map(|(c, operands)| (slot(c), operands)),
            add: residual.map(|(c, r)| (slot(c), r)),
        };
        self.record(i, kernel, shape);
        Ok(())
    }

    /// Norm `i` into every matmul reading it. The norm is absorbed into its last reader in tape
    /// order, where its input is last read.
    fn normed_matvecs(
        &mut self,
        i: usize,
        kinds: &[NormReader],
        kernel: K,
    ) -> Result<(), FoldError> {
        if !self.model.matvec_ends || self.absorbed[i].is_some() || !self.fusions[i].is_empty() {
            return Ok(());
        }
        let ops = &self.ops;
        let takes = |j: usize, r: &NormReader| match *r {
            NormReader::Matvec { kind, weights } => {
                ops.kind(j) == kind
                    && weights.is_none_or(|w| self.model.matvec_norms && self.is_matvec(j, w))
            }
            NormReader::Gathered {
                sort,
                gathered_below,
            } => {
                ops.kind(j) == sort
                    && matches!(*ops.op(j), SubOp::ExpertSort { k, .. }
                        if ops.rows[j].saturating_mul(k.get()) < gathered_below)
            }
        };
        let reads = |j: usize| {
            ops.args[j]
                .iter()
                .filter(|a| matches!(a, Arg::Op(q) if *q == i))
        };
        let readers: Vec<usize> = (0..ops.slot.len())
            .filter(|&j| reads(j).count() > 0)
            .collect();
        let normalizes = |j: usize| {
            kinds.iter().any(|r| takes(j, r))
                && self.absorbed[j].is_none()
                && ops.first_op(j) == Some(i)
                && reads(j).count() == 1
        };
        if readers.len() != self.consumers[i] || !readers.iter().all(|&j| normalizes(j)) {
            return Ok(());
        }
        let Some(&last) = readers.iter().max_by_key(|&&j| ops.pos[j]) else {
            return Ok(());
        };
        self.absorbed[i] = Some(last);
        let norm = self.ops.slot[i];
        for j in readers {
            self.record(j, kernel, FusedShape::NormedMatvec { norm });
        }
        Ok(())
    }

    /// Routing `i` into the first command reading it ([`FoldPattern::RoutedExperts`]): `i` and
    /// the steps its routing took are absorbed into it.
    fn routed_experts(&mut self, i: usize, sort: SubOpKind, bands: &RoutedBands, kernel: K) {
        let ops = &self.ops;
        let SubOp::RouteTopK { .. } = *ops.op(i) else {
            return;
        };
        let routes = |f: &Fusion<K>| matches!(f.shape, FusedShape::Route { .. });
        if self.absorbed[i].is_some()
            || !self.fusions[i].iter().any(routes)
            || ops.rows[i] > bands.rows_through
        {
            return;
        }
        let n = ops.slot.len();
        let reads = |c: usize, p: usize| {
            ops.args[c]
                .iter()
                .any(|a| matches!(a, Arg::Op(q) if *q == p))
        };
        // The routing's steps: `i`, the steps it absorbed, and its epilogues.
        let own = |j: usize| j == i || self.absorbed[j] == Some(i) || self.epilogue[j] == Some(i);
        let mut drivers = Vec::new();
        for c in (0..n).filter(|&c| !own(c) && (0..n).any(|p| own(p) && reads(c, p))) {
            if ops.kind(c) == sort {
                // The sort names the bake's own grouping: a bake that groups its pairs by
                // expert reads them through the sorted copy the sort makes from every row's
                // picks, so the routing command must run first — refuse.
                if let SubOp::ExpertSort {
                    experts,
                    k: sort_k,
                    bundle,
                } = *ops.op(c)
                    && bands.groups_pairs(ops.rows[c], experts, sort_k, bundle)
                {
                    return;
                }
                // The picks' reader: every step reading its rows was taken into a command.
                for r in (0..n).filter(|&r| reads(r, c)) {
                    match self.absorbed[r] {
                        Some(d) if !self.fusions[d].is_empty() => drivers.push(d),
                        _ => return,
                    }
                }
            } else if self.absorbed[c].is_none() && !self.fusions[c].is_empty() {
                drivers.push(c);
            } else {
                return;
            }
        }
        let Some(first) = drivers.into_iter().min_by_key(|&d| ops.pos[d]) else {
            return;
        };
        let taken: Vec<usize> = (0..n).filter(|&j| own(j)).collect();
        let top_k = ops.slot[i];
        for j in taken {
            self.absorbed[j] = Some(first);
            self.epilogue[j] = None;
        }
        self.record(first, kernel, FusedShape::Routed { top_k });
    }

    /// `i`'s K and V `encode` steps — in the construct it was expanded into, not yet taken.
    fn encoded(&mut self, i: usize, encode: SubOpKind, kernel: K) {
        let expansion = &self.ops.lowered.op_expansion;
        let Some(id) = expansion[i].map(|x| x.id) else {
            return;
        };
        let of = |operand: KvOperand| {
            (0..self.ops.slot.len()).find(|&j| {
                self.ops.kind(j) == encode
                    && expansion[j].map(|x| x.id) == Some(id)
                    && matches!(self.ops.op(j), SubOp::KvEncode { operand: o } if *o == operand)
                    && self.absorbed[j].is_none()
            })
        };
        if let (Some(k), Some(v)) = (of(KvOperand::K), of(KvOperand::V)) {
            let (ks, vs) = (self.ops.slot[k], self.ops.slot[v]);
            self.absorb(i, &[k, v], kernel, FusedShape::Encoded { k: ks, v: vs });
        }
    }

    fn route(
        &mut self,
        i: usize,
        sort: SubOpKind,
        pre: &'static [SubOpKind],
        gather: SubOpKind,
        tail: &[&[SubOpKind]; ROUTE_TAIL_STAGES],
        kernel: K,
    ) -> Result<(), FoldError> {
        let Some(s) = self.sole_producer(i, 0, sort)? else {
            return Ok(());
        };
        let ops = &self.ops;
        let logits = ops.in_op(s, 0)?;
        let free = |j: usize| self.absorbed[j].is_none() && self.epilogue[j].is_none();
        let reads_route = |g: usize| -> Result<bool, FoldError> {
            Ok(ops.kind(g) == gather && free(g) && ops.in_op(g, 1)? == Some(i))
        };
        let mut g = None;
        for j in 0..ops.slot.len() {
            if reads_route(j)? && ops.in_op(j, 0)? == logits && logits.is_some() {
                g = Some(j);
                break;
            }
        }
        let Some(g) = g else {
            return Ok(());
        };
        let pre =
            logits.filter(|&l| pre.contains(&ops.kind(l)) && self.consumers[l] == 2 && free(l));
        let mut stages = [None; ROUTE_TAIL_STAGES];
        let (mut cur, mut next) = (g, 0);
        while self.consumers[cur] == 1 {
            let Some(c) = (0..ops.slot.len()).find(|&c| ops.first_op(c) == Some(cur)) else {
                break;
            };
            let Some(st) = (next..ROUTE_TAIL_STAGES).find(|&st| tail[st].contains(&ops.kind(c)))
            else {
                break;
            };
            if !free(c) {
                break;
            }
            (stages[st], next, cur) = (Some(c), st + 1, c);
        }
        let slot = |j: usize| self.ops.slot[j];
        let shape = FusedShape::Route {
            sort: slot(s),
            pre: pre.map(slot),
            gather: slot(g),
            tail: stages.map(|t| t.map(slot)),
        };
        for e in std::iter::once(g).chain(stages.into_iter().flatten()) {
            self.epilogue[e] = Some(i);
        }
        self.absorb(
            i,
            &[s].into_iter().chain(pre).collect::<Vec<_>>(),
            kernel,
            shape,
        );
        Ok(())
    }

    /// The `kind` step producing `j`'s operand `k`, when nothing else reads it and no fold took it.
    fn sole_producer(&self, j: usize, k: u8, kind: SubOpKind) -> Result<Option<usize>, FoldError> {
        let p = self.ops.in_op(j, k)?;
        Ok(p.filter(|&p| {
            self.ops.kind(p) == kind && self.consumers[p] == 1 && self.absorbed[p].is_none()
        }))
    }

    /// `i` drives `kernel`, computing `ops` inside it.
    fn absorb(&mut self, i: usize, ops: &[usize], kernel: K, shape: FusedShape) {
        for &j in ops {
            self.absorbed[j] = Some(i);
        }
        self.record(i, kernel, shape);
    }

    fn record(&mut self, i: usize, kernel: K, shape: FusedShape) {
        self.fusions[i].push(Fusion { kernel, shape });
    }

    fn sibling(&mut self, i: usize, sibling: SubOpKind, kernel: K) {
        let Some(j) = (0..i)
            .rev()
            .find(|&j| self.ops.kind(j) == sibling && self.absorbed[j].is_none())
        else {
            return;
        };
        self.absorbed[j] = Some(i);
        let sibling = self.ops.slot[j];
        self.record(i, kernel, FusedShape::Sibling { sibling });
    }

    fn centred_norm(
        &mut self,
        i: usize,
        [sub, mean, bias]: [SubOpKind; 3],
        kernel: K,
        biased: K,
    ) -> Result<(), FoldError> {
        let ops = &self.ops;
        let Some(sb) = ops.first_op(i) else {
            return Ok(());
        };
        if ops.kind(sb) != sub || self.absorbed[sb].is_some() {
            return Ok(());
        }
        let Some(mu) = ops.in_op(sb, 1)? else {
            return Ok(());
        };
        if ops.kind(mu) != mean || self.absorbed[mu].is_some() {
            return Ok(());
        }
        self.absorbed[sb] = Some(i);
        self.absorbed[mu] = Some(i);
        let b = if self.consumers[i] == 1 {
            (0..ops.slot.len()).find(|&b| ops.kind(b) == bias && ops.first_op(b) == Some(i))
        } else {
            None
        };
        let shape = FusedShape::CentredNorm {
            sub: ops.slot[sb],
            mean: ops.slot[mu],
            bias: b.map(|b| ops.slot[b]),
        };
        if let Some(b) = b {
            self.epilogue[b] = Some(i);
        }
        self.record(i, if b.is_some() { biased } else { kernel }, shape);
        Ok(())
    }

    fn residual_norm(&mut self, i: usize, norm: SubOpKind, add: SubOpKind, kernel: K) {
        let ops = &self.ops;
        let Some(a) = ops.first_op(i) else { return };
        if ops.kind(a) != add {
            return;
        }
        let winner = (0..ops.slot.len())
            .filter(|&j| {
                ops.kind(j) == norm && ops.first_op(j) == Some(a) && self.absorbed[j].is_none()
            })
            .min_by_key(|&j| ops.canonical_rank(j));
        let free = self.absorbed[a].is_none() && self.epilogue[a].is_none();
        // The fused command adds where the norm runs: a reader of the sum that runs before the
        // norm (a DFlash2 target's capture of a layer's output) would read it unwritten.
        let rank = ops.canonical_rank(i);
        let read_before = (0..ops.slot.len()).any(|j| {
            j != i
                && ops.canonical_rank(j) < rank
                && (ops.args[j].iter()).any(|arg| matches!(arg, Arg::Op(q) if *q == a))
        });
        if winner == Some(i)
            && free
            && !read_before
            && self.fusions[a].is_empty()
            && self.fusions[i].is_empty()
        {
            self.absorbed[a] = Some(i);
            let add = ops.slot[a];
            self.record(i, kernel, FusedShape::ResidualNorm { add });
        }
    }

    fn gated(&mut self, i: usize, activations: &[GatedKernel<K>]) -> Result<(), FoldError> {
        let ops = &self.ops;
        let Some(si) = ops.in_op(i, 0)? else {
            return Ok(());
        };
        let Some(act) = activations.iter().find(|a| a.activation == ops.kind(si)) else {
            return Ok(());
        };
        if self.absorbed[si].is_some() {
            return Ok(());
        }
        self.absorbed[si] = Some(i);
        let (mut gate, mut up) = (None, None);
        if self.model.fold_projections {
            if let Some(g) = ops.in_op(si, 0)? {
                self.absorbed[g] = Some(i);
                gate = Some(ops.slot[g]);
            }
            if let Some(u) = ops.in_op(i, 1)? {
                self.absorbed[u] = Some(i);
                up = Some(ops.slot[u]);
            }
        }
        let kernel = if self.model.fold_projections {
            act.fused
        } else {
            act.split
        };
        let activation = ops.slot[si];
        self.record(
            i,
            kernel,
            FusedShape::Gated {
                activation,
                gate,
                up,
            },
        );
        Ok(())
    }

    /// Peel a rope operand chain back from `start`, committing nothing.
    fn peel(
        &self,
        start: usize,
        gain_norm: SubOpKind,
        unit_norm: SubOpKind,
    ) -> Result<Peeled, FoldError> {
        let mut cur = start;
        let mut gain = None;
        let mut folded = Vec::new();
        while self.absorbed[cur].is_none() && self.consumers[cur] == 1 {
            let (view, kind) = (row_preserving_view(self.ops.op(cur)), self.ops.kind(cur));
            if !view && kind == gain_norm {
                gain = self.ops.weight_operand(cur);
            } else if !view && kind != unit_norm {
                break;
            }
            folded.push(cur);
            match self.ops.in_op(cur, 0)? {
                Some(p) => cur = p,
                None => break,
            }
        }
        Ok(Peeled {
            raw: cur,
            gain,
            folded,
        })
    }

    fn normed_rope(
        &mut self,
        i: usize,
        gain_norm: SubOpKind,
        unit_norm: SubOpKind,
        kernel: K,
    ) -> Result<(), FoldError> {
        let Some(rot) = self.absorbed.iter().position(|a| *a == Some(i)) else {
            return Ok(());
        };
        let ops = &self.ops;
        let (q0, k0, v0) = (ops.in_op(rot, 0)?, ops.in_op(i, 0)?, ops.in_op(i, 3)?);
        let (Some(q0), Some(k0), Some(v0)) = (q0, k0, v0) else {
            return Ok(());
        };
        let q = self.peel(q0, gain_norm, unit_norm)?;
        let k = self.peel(k0, gain_norm, unit_norm)?;
        // V is not peeled. The kernel norms each head of the layer's class itself, so it absorbs a
        // unit norm of V only where that norm is one head wide: the rope's V operand IS such a
        // norm (a class of one kv head, whose row is its head), or the per-head view around one
        // (`[m, heads·d] → [m·heads, d]`, the norm, and back to the split's own width). Every op
        // folded is read by the next alone. A norm over any other width is not what the kernel
        // computes, so it never folds.
        let SubOp::RopeAppend {
            attention, attn, ..
        } = ops.op(i)
        else {
            return Ok(());
        };
        let head = attention.class(attn.class()).head_dim().get();
        let single = |j: usize| self.absorbed[j].is_none() && self.consumers[j] == 1;
        let (v, v_folded) = if ops.kind(v0) == unit_norm {
            if ops.cols[v0] != head {
                return Ok(());
            }
            (ops.in_op(v0, 0)?.unwrap_or(v0), vec![v0])
        } else {
            let per_head = |j: usize| match ops.op(j) {
                SubOp::Reshape {
                    rows: RowScale::Times(h),
                    ..
                } => h.get() > 1,
                _ => false,
            };
            let Some(norm) = ops
                .in_op(v0, 0)?
                .filter(|_| row_preserving_view(ops.op(v0)))
            else {
                return Ok(());
            };
            let Some(split) = ops.in_op(norm, 0)?.filter(|s| per_head(*s)) else {
                return Ok(());
            };
            let Some(raw) = ops.in_op(split, 0)? else {
                return Ok(());
            };
            if ops.kind(norm) != unit_norm
                || ops.cols[norm] != head
                || ops.cols[v0] != ops.cols[raw]
            {
                return Ok(());
            }
            (raw, vec![v0, norm, split])
        };
        if !v_folded.iter().all(|j| single(*j)) {
            return Ok(());
        }
        let shape = FusedShape::NormedRope {
            q: ops.slot[q.raw],
            k: ops.slot[k.raw],
            v: ops.slot[v],
            q_gain: q.gain,
            k_gain: k.gain,
        };
        for f in q.folded.iter().chain(&k.folded).chain(&v_folded) {
            self.absorbed[*f] = Some(i);
        }
        self.record(i, kernel, shape);
        Ok(())
    }

    /// Add `i` with a norm only it reads as either operand: the norm folds into it.
    fn norm_add(&mut self, i: usize, norm: SubOpKind, kernel: K) -> Result<(), FoldError> {
        if self.absorbed[i].is_some() || self.epilogue[i].is_some() || !self.fusions[i].is_empty() {
            return Ok(());
        }
        let ops = &self.ops;
        for k in 0..2u8 {
            let Some(nrm) = ops.in_op(i, k)? else {
                continue;
            };
            let free = self.absorbed[nrm].is_none() && self.fusions[nrm].is_empty();
            if ops.kind(nrm) != norm || !free || self.consumers[nrm] != 1 {
                continue;
            }
            let Some(gain) = ops.weight_operand(nrm) else {
                continue;
            };
            ops.arg(i, 1 - k)?;
            let shape = FusedShape::NormAdd {
                norm: ops.slot[nrm],
                delta: ops.operand(nrm, 0),
                residual: ops.operand(i, 1 - k),
                gain,
            };
            self.absorbed[nrm] = Some(i);
            self.record(i, kernel, shape);
            return Ok(());
        }
        Ok(())
    }

    fn norm_add_scale(
        &mut self,
        i: usize,
        add: SubOpKind,
        norm: SubOpKind,
        kernel: K,
    ) -> Result<(), FoldError> {
        let ops = &self.ops;
        // Every step of the chain free: no other fold took it whole or in part.
        let free = |j: usize| {
            self.absorbed[j].is_none() && self.epilogue[j].is_none() && self.fusions[j].is_empty()
        };
        let Some(a) = ops.in_op(i, 0)? else {
            return Ok(());
        };
        if !free(i) || ops.kind(a) != add || !free(a) {
            return Ok(());
        }
        let Some(nrm) = ops.in_op(a, 0)? else {
            return Ok(());
        };
        if ops.kind(nrm) != norm || !free(nrm) {
            return Ok(());
        }
        let Some(delta) = ops.in_op(nrm, 0)? else {
            return Ok(());
        };
        let (Some(gain), Some(scale)) = (ops.weight_operand(nrm), ops.weight_operand(i)) else {
            return Ok(());
        };
        ops.arg(a, 1)?;
        let shape = FusedShape::NormAddScale {
            add: ops.slot[a],
            norm: ops.slot[nrm],
            delta: ops.slot[delta],
            residual: ops.operand(a, 1),
            gain,
            scale,
        };
        self.absorbed[a] = Some(i);
        self.absorbed[nrm] = Some(i);
        self.record(i, kernel, shape);
        Ok(())
    }

    fn finish(self) -> TapeFolds<K> {
        let slot = &self.ops.slot;
        let by_slot = |v: &[Option<usize>]| {
            v.iter()
                .enumerate()
                .filter_map(|(j, w)| w.map(|w| (slot[j], slot[w])))
                .collect()
        };
        TapeFolds {
            absorbed_ops: (self.absorbed.iter().enumerate())
                .filter_map(|(j, w)| w.map(|w| (j, w)))
                .collect(),
            epilogue_ops: (self.epilogue.iter().enumerate())
                .filter_map(|(j, of)| {
                    of.filter(|of| self.absorbed[*of].is_none())
                        .map(|of| (j, of))
                })
                .collect(),
            absorbed: by_slot(&self.absorbed),
            epilogue: by_slot(&self.epilogue),
            windows: by_slot(&self.window_of),
            fusions: self
                .fusions
                .into_iter()
                .enumerate()
                .filter(|(_, f)| !f.is_empty())
                .map(|(j, f)| (slot[j], f))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extent::{Dims, Extent};
    use crate::fixtures::{
        INT8_SHAPED_CODEC, front_end_lowered, one_layer_attention, one_layer_input_shaped,
    };
    use crate::handoff::{Expansion, ExpansionId};
    use crate::kv_codec::expand_kv_codec;
    use crate::lower::test_schemes::{E4M3_PER_CHANNEL, E4M3_PER_CHANNEL_ROW};
    use crate::lower::{ArchOp, GemmWeight, InputRef, LoweringInput, OpDesc};
    use crate::subtile_ir::{
        AttnMask, EwKind, GainConvention, RopeFormTag, RowScale, SourceShape, ValidatedGraph,
        lower_region,
    };
    use crate::subtile_tape::{Instr, lower_dag_to_tape};
    use InputRef::{Ext, Op};
    use scratchy_ir::model_facts::HeadDim;

    /// A neutral kernel identity per fold.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Kern {
        Rope,
        Centred,
        CentredBiased,
        Residual,
        GeluSplit,
        GeluFused,
        NormedRope,
        NormAddScale,
        ExpertGated,
        ExpertUngated,
        ExpertCombined,
        Route,
        Encoded,
        Normed,
        Epilogue,
        Rows,
        Routed,
        RopedAttention,
        Siblings,
        Concat,
    }

    const SWEEPS: &[&[FoldPattern<Kern>]] = {
        use SubOpKind as K;
        &[
            &[
                FoldPattern::Sibling {
                    driver: K::RopeAppend,
                    sibling: K::RopeRotate,
                    kernel: Kern::Rope,
                },
                FoldPattern::CentredNorm {
                    norm: K::RmsNorm,
                    sub: K::Sub,
                    mean: K::Mean,
                    bias: K::BiasAdd,
                    kernel: Kern::Centred,
                    biased: Kern::CentredBiased,
                },
                FoldPattern::MatvecEpilogue {
                    anchor: K::MatmulTile,
                    weights: Some(&[Row::DENSE]),
                    bias: Some(K::BiasAdd),
                    scale: Some(K::ScalarMul),
                    gate_scale: None,
                    add: K::Add,
                    gated: &[K::Gelu, K::Mul],
                    kernel: Kern::Epilogue,
                },
                FoldPattern::NormedMatvecs {
                    norm: K::RmsNorm,
                    readers: &[
                        NormReader::Matvec {
                            kind: K::MatmulTile,
                            weights: Some(&[Row::DENSE]),
                        },
                        NormReader::Matvec {
                            kind: K::RouterLogits,
                            weights: None,
                        },
                        NormReader::Gathered {
                            sort: K::ExpertSort,
                            gathered_below: 64,
                        },
                    ],
                    kernel: Kern::Normed,
                },
                FoldPattern::NormedMatvecs {
                    norm: K::RouterNorm,
                    readers: &[NormReader::Matvec {
                        kind: K::RouterLogits,
                        weights: None,
                    }],
                    kernel: Kern::Normed,
                },
                FoldPattern::ResidualNorm {
                    norm: K::RmsNorm,
                    add: K::Add,
                    kernel: Kern::Residual,
                },
                FoldPattern::Gated {
                    mul: K::Mul,
                    activations: &[GatedKernel {
                        activation: K::Gelu,
                        split: Kern::GeluSplit,
                        fused: Kern::GeluFused,
                    }],
                },
            ],
            &[
                FoldPattern::NormedRope {
                    rope: K::RopeAppend,
                    gain_norm: K::RmsNorm,
                    unit_norm: K::RmsNormUnit,
                    kernel: Kern::NormedRope,
                },
                FoldPattern::NormAddScale {
                    scale: K::ScalarWeightMul,
                    add: K::Add,
                    norm: K::RmsNorm,
                    kernel: Kern::NormAddScale,
                },
                FoldPattern::ExpertActivation {
                    act: K::ExpertGatedAct,
                    matmul: K::ExpertMatmul,
                    kernel: Kern::ExpertGated,
                },
                FoldPattern::ExpertActivation {
                    act: K::ExpertAct,
                    matmul: K::ExpertMatmul,
                    kernel: Kern::ExpertUngated,
                },
                FoldPattern::ExpertCombined {
                    combine: K::ExpertCombine,
                    unsort: K::ExpertUnsort,
                    matmul: K::ExpertMatmul,
                    kernel: Kern::ExpertCombined,
                },
                FoldPattern::Route {
                    top_k: K::RouteTopK,
                    sort: K::RouteArgsort,
                    pre: &[K::RouteSoftmax, K::RouteSigmoidBias, K::RouteBias],
                    gather: K::RouteGatherScores,
                    tail: &[
                        &[K::RouteScale],
                        &[K::RouteSoftmax, K::RouteRenorm],
                        &[K::RouteExpertScale],
                        &[K::RouteScale],
                    ],
                    kernel: Kern::Route,
                },
            ],
            &[
                FoldPattern::Encoded {
                    writer: K::RopeAppend,
                    encode: K::KvEncode,
                    kernel: Kern::Encoded,
                },
                FoldPattern::RoutedExperts {
                    top_k: K::RouteTopK,
                    sort: K::ExpertSort,
                    bands: &RoutedBands {
                        rows_through: 8,
                        grouped_pairs: 64,
                        grouped_bundles: &[crate::subtile_ir::ExpertBundle::SwitchGlu],
                        sorted_per_expert: 0.5..1.0,
                        grouped_per_expert: 4.0,
                        decode_rows: 0,
                        lane_rows: 0,
                    },
                    kernel: Kern::Routed,
                },
            ],
        ]
    };

    const TABLE: FusionTable<Kern> = FusionTable {
        counted: &[],
        sweeps: SWEEPS,
        rows: None,
    };

    const SPLIT: ModelFoldFacts = ModelFoldFacts {
        fold_projections: false,
        matvec_ends: false,
        matvec_norms: false,
        row_programs: false,
        hidden_out: false,
    };

    const ADD: ArchOp = SubOp::Elementwise(EwKind::Add);
    const MUL: ArchOp = SubOp::Elementwise(EwKind::Mul);
    const RMS: ArchOp = SubOp::RmsNorm {
        eps: 1e-6,
        gain: GainConvention::Scale,
    };

    fn gemm(n: u32, inputs: Vec<InputRef>) -> OpDesc {
        let weight = GemmWeight::DENSE;
        op(SubOp::MatmulTile { n, weight }, 1, inputs)
    }

    fn op(op: ArchOp, m: u32, inputs: Vec<InputRef>) -> OpDesc {
        OpDesc::literal(op, m, inputs)
    }

    fn norm(inputs: Vec<InputRef>) -> OpDesc {
        op(RMS, 1, inputs)
    }

    fn weights(n: usize) -> Vec<SourceBinding> {
        (0..n as u32)
            .map(|id| SourceBinding::Weight { id, index: None })
            .collect()
    }

    /// Fold `ops` over `sources`; returns the slot each op's step writes, and the folds.
    fn fold(
        sources: &[(u32, u32)],
        bindings: Vec<SourceBinding>,
        ops: Vec<OpDesc>,
        tiles: &[(usize, u32)],
        table: &FusionTable<Kern>,
        model: ModelFoldFacts,
    ) -> (Vec<SlotId>, TapeFolds<Kern>) {
        let mut op_tiles = vec![None; ops.len()];
        for &(j, t) in tiles {
            op_tiles[j] = Some((t, 0));
        }
        let op_expansion = vec![None; ops.len()];
        let lowered = LoweredDecode::new(
            LoweringInput {
                dims: Dims::default(),
                sources: sources
                    .iter()
                    .map(|&(rows, cols)| SourceShape::lit(rows, cols))
                    .collect(),
                result: ops.len() - 1,
                exported: None,
                ops,
            },
            bindings,
            op_tiles,
            Default::default(),
            op_expansion,
            Vec::new(),
        )
        .expect("a fold fixture names at most one embed row");
        fold_lowered(&lowered, table, model)
    }

    /// Fold `lowered`; returns the slot each op's step writes, and the folds. `attention` is
    /// the fixture's attention facts — a body without an attention op never reads it.
    fn fold_lowered(
        lowered: &LoweredDecode,
        table: &FusionTable<Kern>,
        model: ModelFoldFacts,
    ) -> (Vec<SlotId>, TapeFolds<Kern>) {
        let graph = lower_region(&lowered.input, std::num::NonZeroU32::MAX);
        let tape = lower_dag_to_tape(&ValidatedGraph::new(&graph).expect("a valid fixture"));
        let slots = tape
            .instrs()
            .iter()
            .filter_map(|i| match i {
                Instr::Compute { writes, .. } => Some(*writes),
                _ => None,
            })
            .collect();
        let folds = fold_tape(&graph, &tape, lowered, table, model).expect("the fixture folds");
        (slots, folds)
    }

    const ENDS: ModelFoldFacts = ModelFoldFacts {
        fold_projections: false,
        matvec_ends: true,
        matvec_norms: true,
        row_programs: false,
        hidden_out: false,
    };

    /// The band past the one-row bucket: ends fold, but a matvec that carries weights no longer
    /// takes the norm with them.
    const BAND: ModelFoldFacts = ModelFoldFacts {
        fold_projections: false,
        matvec_ends: true,
        matvec_norms: false,
        row_programs: false,
        hidden_out: false,
    };

    /// The sibling-matmul table: up to three dense matmuls off one input in a band, with the
    /// widths of 64 at most 64 and of 256 in two bands, and a matmul an activation reads left to
    /// the gated fold.
    const SIBLINGS: FusionTable<Kern> = FusionTable {
        counted: &[],
        sweeps: &[&[FoldPattern::SiblingMatmuls {
            matmul: SubOpKind::MatmulTile,
            weights: &[Row::DENSE, E4M3_PER_CHANNEL_ROW],
            max: 3,
            bands: &[
                ColsBand {
                    multiple: 256,
                    max: u32::MAX,
                },
                ColsBand {
                    multiple: 8,
                    max: 64,
                },
            ],
            gated: &[SubOpKind::Silu],
            kernel: Kern::Siblings,
        }]],
        rows: None,
    };

    /// Three same-band matmuls off one norm fold into the first on the tape, each other one its
    /// epilogue; a fourth (past `max`), one of another band, one of another input and one a gated
    /// activation reads stay their own.
    #[test]
    fn sibling_matmuls_off_one_input_fold_into_the_first() {
        let ops = vec![
            norm(vec![Ext(0), Ext(1)]),
            gemm(256, vec![Op(0), Ext(2)]),
            gemm(256, vec![Op(0), Ext(3)]),
            gemm(16, vec![Op(0), Ext(4)]),
            gemm(256, vec![Op(0), Ext(5)]),
            gemm(16, vec![Op(0), Ext(6)]),
            gemm(256, vec![Op(0), Ext(7)]),
            gemm(256, vec![Op(1), Ext(8)]),
            gemm(256, vec![Op(0), Ext(9)]),
            op(SubOp::Elementwise(EwKind::Silu), 1, vec![Op(8)]),
            op(MUL, 1, vec![Op(9), Op(4)]),
            op(ADD, 1, vec![Op(1), Op(2)]),
            op(ADD, 1, vec![Op(11), Op(6)]),
            op(ADD, 1, vec![Op(12), Op(7)]),
            op(ADD, 1, vec![Op(13), Op(10)]),
            op(ADD, 1, vec![Op(3), Op(5)]),
            gemm(256, vec![Op(15), Ext(10)]),
            op(ADD, 1, vec![Op(14), Op(16)]),
        ];
        let src = [
            (1, 64),
            (1, 64),
            (64, 256),
            (64, 256),
            (64, 16),
            (64, 256),
            (64, 16),
            (64, 256),
            (256, 256),
            (64, 256),
            (16, 256),
        ];
        let (s, f) = fold(&src, weights(11), ops, &[], &SIBLINGS, SPLIT);
        let siblings = |slots: [Option<SlotId>; SIBLING_MATMULS]| Fusion {
            kernel: Kern::Siblings,
            shape: FusedShape::SiblingMatmuls { slots },
        };
        assert_eq!(f.driven(s[1]), [siblings([Some(s[2]), Some(s[4]), None])]);
        assert_eq!(f.role(s[2]), StepRole::Epilogue { of: s[1] });
        assert_eq!(f.role(s[4]), StepRole::Epilogue { of: s[1] });
        // Past `max`: the fourth 256-band matmul off the norm leads no group of its own either,
        // since its one free sibling (the gated one) is not free.
        assert_eq!(f.role(s[6]), StepRole::Kept);
        // The narrow band groups apart.
        assert_eq!(f.driven(s[3]), [siblings([Some(s[5]), None, None])]);
        assert_eq!(f.role(s[5]), StepRole::Epilogue { of: s[3] });
        // Another input; a matmul the activation reads.
        assert_eq!(f.role(s[7]), StepRole::Kept);
        assert_eq!(f.role(s[8]), StepRole::Kept);
    }

    /// A sibling group's members share their weights' scheme: two e4m3 matmuls off one norm group
    /// together, each binding its own scale, and two dense ones apart from them, never one group
    /// of both.
    #[test]
    fn sibling_matmuls_group_only_with_their_own_weights() {
        let e4m3 = |inputs| {
            let weight =
                GemmWeight::mint(E4M3_PER_CHANNEL, 256, 64).expect("a per-channel e4m3 weight");
            op(SubOp::MatmulTile { n: 256, weight }, 1, inputs)
        };
        let ops = vec![
            norm(vec![Ext(0), Ext(1)]),
            e4m3(vec![Op(0), Ext(2), Ext(3)]),
            gemm(256, vec![Op(0), Ext(4)]),
            e4m3(vec![Op(0), Ext(5), Ext(6)]),
            gemm(256, vec![Op(0), Ext(7)]),
            op(ADD, 1, vec![Op(1), Op(2)]),
            op(ADD, 1, vec![Op(5), Op(3)]),
            op(ADD, 1, vec![Op(6), Op(4)]),
        ];
        let (w, scale) = ((64, 256), (1, 256));
        let src = [(1, 64), (1, 64), w, scale, w, w, scale, w];
        let mut bindings = weights(src.len());
        for id in [3, 6] {
            bindings[id] = SourceBinding::WeightScale {
                id: id as u32 - 1,
                index: None,
            };
        }
        let (s, f) = fold(&src, bindings, ops, &[], &SIBLINGS, SPLIT);
        let siblings = |slots: [Option<SlotId>; SIBLING_MATMULS]| Fusion {
            kernel: Kern::Siblings,
            shape: FusedShape::SiblingMatmuls { slots },
        };
        assert_eq!(f.driven(s[1]), [siblings([Some(s[3]), None, None])]);
        assert_eq!(f.role(s[3]), StepRole::Epilogue { of: s[1] });
        assert_eq!(f.driven(s[2]), [siblings([Some(s[4]), None, None])]);
        assert_eq!(f.role(s[4]), StepRole::Epilogue { of: s[2] });
    }

    #[test]
    fn a_norm_only_matvecs_read_folds_into_each() {
        let ops = |reader: OpDesc| {
            vec![
                norm(vec![Ext(0), Ext(1)]),
                gemm(64, vec![Op(0), Ext(2)]),
                reader,
                op(MUL, 1, vec![Op(1), Op(2)]),
            ]
        };
        let matvec = || gemm(64, vec![Op(0), Ext(3)]);
        let src = [(1, 64), (1, 64), (64, 64), (64, 64)];
        let (s, f) = fold(&src, weights(4), ops(matvec()), &[], &TABLE, ENDS);
        // Absorbed into its last reader, where the input it reads is last read.
        assert_eq!(f.role(s[0]), StepRole::Absorbed { into: s[2] });
        let reads = Fusion {
            kernel: Kern::Normed,
            shape: FusedShape::NormedMatvec { norm: s[0] },
        };
        assert_eq!(f.driven(s[1]), [reads]);
        assert_eq!(f.driven(s[2]), [reads]);
        // A model whose matvecs do not take their ends, or a norm another kind of step reads too.
        let (s, f) = fold(&src, weights(4), ops(matvec()), &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[0]), StepRole::Kept);
        let (s, f) = fold(
            &src,
            weights(4),
            ops(op(ADD, 1, vec![Op(0), Op(1)])),
            &[],
            &TABLE,
            ENDS,
        );
        assert_eq!(f.role(s[0]), StepRole::Kept);
        // The band past the one-row bucket: a matvec that carries weights leaves the norm alone.
        let (s, f) = fold(&src, weights(4), ops(matvec()), &[], &TABLE, BAND);
        assert_eq!(f.role(s[0]), StepRole::Kept);
    }

    /// A forward's final hidden state is an output when the model exports it (an MTP head reads
    /// it): the one-row vocabulary matvec reading it no longer absorbs its norm.
    #[test]
    fn an_exported_final_hidden_keeps_its_norm() {
        let ops = vec![norm(vec![Ext(0), Ext(1)]), gemm(64, vec![Op(0), Ext(2)])];
        let src = [(1, 64), (1, 64), (64, 64)];
        let (s, f) = fold(&src, weights(3), ops.clone(), &[], &TABLE, ENDS);
        assert_eq!(f.role(s[0]), StepRole::Absorbed { into: s[1] });
        let exported = ModelFoldFacts {
            hidden_out: true,
            ..ENDS
        };
        let (s, f) = fold(&src, weights(3), ops, &[], &TABLE, exported);
        assert_eq!(f.role(s[0]), StepRole::Kept);
    }

    #[test]
    fn a_router_norm_only_its_logits_read_folds_into_them() {
        use crate::subtile_ir::{NumExperts, RouterBundle};
        use std::num::NonZeroU32;
        let experts = NumExperts::new(NonZeroU32::new(16).expect("16 experts"));
        let router = RouterBundle::Gemma;
        let src = [(1, 64), (1, 64), (16, 64)];
        let ops = vec![
            op(
                SubOp::RouterNorm { eps: 1e-6, router },
                1,
                vec![Ext(0), Ext(1)],
            ),
            op(
                SubOp::RouterLogits { experts, router },
                1,
                vec![Op(0), Ext(2)],
            ),
            op(SubOp::RouteArgsort, 1, vec![Op(1)]),
        ];
        let (s, f) = fold(&src, weights(3), ops.clone(), &[], &TABLE, ENDS);
        assert_eq!(f.role(s[0]), StepRole::Absorbed { into: s[1] });
        let reads = Fusion {
            kernel: Kern::Normed,
            shape: FusedShape::NormedMatvec { norm: s[0] },
        };
        assert_eq!(f.driven(s[1]), [reads]);
        // The band past the one-row bucket: a router's weightless logits still take the norm.
        let (s, f) = fold(&src, weights(3), ops.clone(), &[], &TABLE, BAND);
        assert_eq!(f.role(s[0]), StepRole::Absorbed { into: s[1] });
        // A model whose matvecs do not take their ends.
        let (s, f) = fold(&src, weights(3), ops, &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[0]), StepRole::Kept);
    }

    #[test]
    fn a_norm_a_router_gathered_experts_and_a_shared_matvec_read_folds_into_each() {
        use crate::lower::ExpertWeight;
        use crate::subtile_ir::{
            ExpertBundle, ExpertProj, GatedAct, NumExperts, RouterBundle, TopK,
        };
        use std::num::NonZeroU32;
        let experts = NumExperts::new(NonZeroU32::new(16).expect("16 experts"));
        let k = TopK::new(NonZeroU32::new(2).expect("top 2"));
        let (router, bundle) = (RouterBundle::SharedFused, ExpertBundle::SharedFused);
        let matmul = |proj, m, inputs| {
            let weight =
                ExpertWeight::mint(crate::lower::test_schemes::uint_grouped(4, 64), 64, 64)
                    .unwrap();
            let n = 32;
            op(
                SubOp::ExpertMatmul {
                    proj,
                    n,
                    k,
                    weight,
                    bundle,
                },
                m,
                inputs,
            )
        };
        let dense = SubOp::MatmulTile {
            n: 64,
            weight: GemmWeight::DENSE,
        };
        // A MoE block's input norm, read by its router's logits, the expert sort its picks feed
        // and a shared expert's matvec.
        let ops = |m: u32| {
            vec![
                op(RMS, m, vec![Ext(0), Ext(1)]),
                op(
                    SubOp::RouterLogits { experts, router },
                    m,
                    vec![Op(0), Ext(2)],
                ),
                op(SubOp::RouteArgsort, m, vec![Op(1)]),
                op(SubOp::RouteTopK { k }, m, vec![Op(2)]),
                op(
                    SubOp::ExpertSort { experts, k, bundle },
                    m,
                    vec![Op(0), Op(3)],
                ),
                matmul(ExpertProj::Gate, m, vec![Op(4), Op(4), Ext(3)]),
                matmul(ExpertProj::Up, m, vec![Op(4), Op(4), Ext(3)]),
                op(
                    SubOp::ExpertGatedAct {
                        act: GatedAct::Silu,
                    },
                    m,
                    vec![Op(5), Op(6)],
                ),
                op(dense, m, vec![Op(0), Ext(4)]),
                op(MUL, m, vec![Op(7), Op(8)]),
            ]
        };
        let src = |m| [(m, 64), (1, 64), (16, 64), (32, 64), (64, 64)];
        let (s, f) = fold(&src(1), weights(5), ops(1), &[], &TABLE, ENDS);
        assert_eq!(f.role(s[0]), StepRole::Absorbed { into: s[8] });
        let reads = Fusion {
            kernel: Kern::Normed,
            shape: FusedShape::NormedMatvec { norm: s[0] },
        };
        for j in [1, 4, 8] {
            assert_eq!(f.driven(s[j]), [reads], "step {j}");
        }
        // 32 rows of 2 picks: the experts read a sorted copy of the rows, which the norm writes.
        let (s, f) = fold(&src(32), weights(5), ops(32), &[], &TABLE, ENDS);
        assert_eq!(f.role(s[0]), StepRole::Kept);
        // The band past the one-row bucket: the shared expert's matvec carries weights, so the
        // whole fold stands down — every reader takes the norm or none does.
        let (s, f) = fold(&src(1), weights(5), ops(1), &[], &TABLE, BAND);
        assert_eq!(f.role(s[0]), StepRole::Kept);
    }

    #[test]
    fn a_routing_only_expert_commands_read_folds_into_each_of_them() {
        use crate::lower::ExpertWeight;
        use crate::subtile_ir::{
            ExpertBundle, ExpertProj, GatedAct, NumExperts, RouterBundle, SharedExpertBound, TopK,
        };
        use std::num::NonZeroU32;
        let nz = |n: u32| NonZeroU32::new(n).expect("nonzero");
        let (router, bundle) = (RouterBundle::Gemma, ExpertBundle::SwitchGlu);
        // Gemma's block: logits, the routing, then the experts reading its picks and scores; over
        // `rows` rows, each picking `top_k` of `experts`.
        let ops = |scores_read_again: bool, rows: u32, experts: u32, top_k: u32| {
            let (experts, k) = (NumExperts::new(nz(experts)), TopK::new(nz(top_k)));
            let matmul = |proj, n, inputs| {
                let weight =
                    ExpertWeight::mint(crate::lower::test_schemes::uint_grouped(4, 64), 64, 64)
                        .unwrap();
                let m = SubOp::ExpertMatmul {
                    proj,
                    n,
                    k,
                    weight,
                    bundle,
                };
                op(m, rows, inputs)
            };
            let sort = SubOp::ExpertSort { experts, k, bundle };
            let combine = SubOp::ExpertCombine {
                hidden: 64,
                shared: SharedExpertBound(None),
            };
            let (gate, up, down) = (ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down);
            let mut v = vec![
                op(
                    SubOp::RouterLogits { experts, router },
                    rows,
                    vec![Ext(0), Ext(1)],
                ),
                op(SubOp::RouteArgsort, rows, vec![Op(0)]),
                op(SubOp::RouteTopK { k }, rows, vec![Op(1)]),
                op(SubOp::RouteGatherScores, rows, vec![Op(0), Op(2)]),
                op(SubOp::RouteSoftmax, rows, vec![Op(3)]),
                op(sort, rows, vec![Ext(0), Op(2)]),
                matmul(gate, 32, vec![Op(5), Op(5), Ext(2)]),
                matmul(up, 32, vec![Op(5), Op(5), Ext(2)]),
                op(
                    SubOp::ExpertGatedAct {
                        act: GatedAct::Gelu,
                    },
                    rows,
                    vec![Op(6), Op(7)],
                ),
                matmul(down, 64, vec![Op(8), Op(5), Ext(2)]),
                op(SubOp::ExpertUnsort, rows, vec![Op(9), Op(5)]),
                op(combine, rows, vec![Op(10), Op(4)]),
            ];
            if scores_read_again {
                v.push(op(SubOp::ScalarMul { scale: 2.0 }, rows, vec![Op(4)]));
            }
            v
        };
        let bands = |scores_read_again, rows, experts, top_k| {
            let src = [(rows, 64), (experts, 64), (64, 64)];
            fold(
                &src,
                weights(3),
                ops(scores_read_again, rows, experts, top_k),
                &[],
                &TABLE,
                ENDS,
            )
        };
        let routed = |f: &TapeFolds<Kern>, s: &[SlotId]| match f.role(s[8]) {
            StepRole::Drives(Fusion {
                kernel: Kern::Routed,
                shape: FusedShape::Routed { top_k },
            }) => *top_k == s[2],
            _ => false,
        };
        let route = |f: &TapeFolds<Kern>, s: &[SlotId]| {
            matches!(
                f.role(s[2]),
                StepRole::Drives(Fusion {
                    kernel: Kern::Route,
                    ..
                })
            )
        };
        // One row: the routing's steps run in the gated activation's command, the first reading them.
        let (s, f) = bands(false, 1, 16, 2);
        for j in [1, 2, 3, 4] {
            assert_eq!(f.role(s[j]), StepRole::Absorbed { into: s[8] }, "step {j}");
        }
        let routed_fusion = Fusion {
            kernel: Kern::Routed,
            shape: FusedShape::Routed { top_k: s[2] },
        };
        assert_eq!(f.role(s[8]), StepRole::Drives(&routed_fusion));
        assert!(matches!(
            f.role(s[11]),
            StepRole::Drives(Fusion {
                kernel: Kern::ExpertCombined,
                ..
            })
        ));
        assert_eq!(f.role(s[5]), StepRole::Kept);
        // The verify-sized rows too, their pairs still gathered: a routed command's pairs run
        // apart, each knowing its own row's picks only. Qwen3.6's bucket 8 — 256 experts, top 8,
        // a quarter pair an expert — is the widest of them.
        for (rows, experts, top_k) in [(2, 16, 2), (8, 16, 2), (8, 256, 8)] {
            let (s, f) = bands(false, rows, experts, top_k);
            assert!(routed(&f, &s), "{rows} rows, {experts} experts");
        }
        // Past the bands' rows, or a bake that groups its pairs by expert — Gemma-4's bucket 8,
        // 128 experts at top 8, one pair in two, the sorted band: the sort's copy needs every
        // row's picks, so the routing is its own command before it.
        for (rows, experts, top_k) in [(16, 16, 2), (8, 128, 8)] {
            let (s, f) = bands(false, rows, experts, top_k);
            assert!(route(&f, &s), "{rows} rows, {experts} experts");
        }
        // Its scores read by a step no command took: the routing is its own command.
        let (s, f) = bands(true, 1, 16, 2);
        assert!(route(&f, &s));
        // No model fact of its own: even a model whose matvecs take no ends folds — the
        // verify-sized buckets sit past the matvec band, and the expert command reads the
        // logits where the routing command did, on values already complete.
        let (s, f) = fold(
            &[(1, 64), (16, 64), (32, 64)],
            weights(3),
            ops(false, 1, 16, 2),
            &[],
            &TABLE,
            SPLIT,
        );
        assert!(routed(&f, &s));
    }

    const ROWS: FusionTable<Kern> = FusionTable {
        counted: &[],
        sweeps: SWEEPS,
        rows: Some(RowFold {
            // Before the sweeps: the residual norm fold would take the add first.
            after_sweep: 0,
            kinds: &[SubOpKind::RmsNorm, SubOpKind::Add, SubOpKind::ScalarMul],
            steps: 8,
            inputs: 4,
            outputs: 3,
            kernel: Kern::Rows,
        }),
    };

    const ROW_FACTS: ModelFoldFacts = ModelFoldFacts {
        fold_projections: false,
        matvec_ends: false,
        matvec_norms: false,
        row_programs: true,
        hidden_out: false,
    };

    #[test]
    fn row_steps_group_back_from_the_last_while_their_readers_come_after() {
        let src = [(1, 64), (64, 64), (1, 64), (1, 64)];
        // norm(x) + r, then norm of that: one program, the add read on after it.
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            gemm(64, vec![Ext(0), Ext(1)]),
            norm(vec![Op(0), Ext(2)]),
            op(ADD, 1, vec![Op(2), Op(1)]),
            norm(vec![Op(3), Ext(3)]),
            gemm(64, vec![Op(4), Ext(1)]),
            op(MUL, 1, vec![Op(5), Op(3)]),
        ];
        let (s, f) = fold(&src, weights(4), ops.clone(), &[], &ROWS, ROW_FACTS);
        assert_eq!(f.role(s[2]), StepRole::Absorbed { into: s[4] });
        assert_eq!(f.role(s[3]), StepRole::Epilogue { of: s[4] });
        let mut steps = [None; ROW_PROGRAM_STEPS];
        steps[..3].copy_from_slice(&[Some(s[2]), Some(s[3]), Some(s[4])]);
        let program = Fusion {
            kernel: Kern::Rows,
            shape: FusedShape::RowProgram { steps },
        };
        assert_eq!(f.role(s[4]), StepRole::Drives(&program));
        // Off: the add folds into the norm, as without a row fold.
        let (s, f) = fold(&src, weights(4), ops, &[], &ROWS, SPLIT);
        assert_eq!(f.role(s[3]), StepRole::Absorbed { into: s[4] });

        // A step reading the add BEFORE the last norm: the add cannot wait for it, so the program
        // ends at the add, and the last norm stays on its own.
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            gemm(64, vec![Ext(0), Ext(1)]),
            norm(vec![Op(0), Ext(2)]),
            op(ADD, 1, vec![Op(2), Op(1)]),
            gemm(64, vec![Op(3), Ext(1)]),
            norm(vec![Op(3), Ext(3)]),
            op(MUL, 1, vec![Op(4), Op(5)]),
        ];
        let (s, f) = fold(&src, weights(4), ops, &[], &ROWS, ROW_FACTS);
        assert_eq!(f.role(s[2]), StepRole::Absorbed { into: s[3] });
        assert!(matches!(
            f.role(s[3]),
            StepRole::Drives(Fusion {
                kernel: Kern::Rows,
                ..
            })
        ));
        assert_eq!(f.role(s[5]), StepRole::Kept);
    }

    #[test]
    fn a_matvecs_bias_scale_and_residual_add_fold_into_it() {
        let bias = || SubOp::Elementwise(EwKind::BiasAdd);
        let scale = || SubOp::ScalarMul { scale: 0.25 };
        let src = [(1, 64), (64, 64), (1, 64)];
        // gemm → bias → scale → add(delta, residual) → norm: every step after the gemm is its
        // chain. The chain MUST be the delta at operand 0: the epilogue's kernel adds its dot
        // into y reading the residual from y, so the add's output colour (operand 1's, the
        // accumulator) has to BE the residual's — which only the delta-at-0 spelling gives.
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            op(bias(), 1, vec![Op(0), Ext(1)]),
            op(scale(), 1, vec![Op(1)]),
            op(ADD, 1, vec![Op(2), Ext(0)]),
            norm(vec![Op(3), Ext(2)]),
        ];
        let (s, f) = fold(&src, weights(3), ops.clone(), &[], &TABLE, ENDS);
        assert_eq!(f.role(s[1]), StepRole::Absorbed { into: s[0] });
        assert_eq!(f.role(s[2]), StepRole::Absorbed { into: s[0] });
        assert_eq!(f.role(s[3]), StepRole::Epilogue { of: s[0] });
        let chain = Fusion {
            kernel: Kern::Epilogue,
            shape: FusedShape::MatvecEpilogue {
                bias: Some(s[1]),
                scale: Some(s[2]),
                gate_scale: None,
                add: Some((
                    s[3],
                    StepOperand {
                        step: s[3],
                        operand: OperandIx(1),
                    },
                )),
            },
        };
        assert_eq!(f.role(s[0]), StepRole::Drives(&chain));
        // The norm reading the add does not take it whole.
        assert_eq!(f.role(s[4]), StepRole::Kept);
        // Off: the add folds into the norm.
        let (s, f) = fold(&src, weights(3), ops, &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[3]), StepRole::Absorbed { into: s[4] });
        assert!(f.driven(s[0]).is_empty());

        // The accumulator spelling — `add(residual, delta)`, the chain at operand 1 — must NOT
        // fold: the kernel would add its dot into its own output buffer and the true residual
        // (operand 0) would never be read. GLM-4.5's moe sum (`routed + shared`) is spelled
        // this way; folding it dropped every routed expert's contribution at M1.
        let ops = vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            op(bias(), 1, vec![Op(0), Ext(1)]),
            op(scale(), 1, vec![Op(1)]),
            op(ADD, 1, vec![Ext(0), Op(2)]),
            norm(vec![Op(3), Ext(2)]),
        ];
        let (s, f) = fold(&src, weights(3), ops, &[], &TABLE, ENDS);
        assert_eq!(f.role(s[1]), StepRole::Absorbed { into: s[0] });
        // The chain now ends at the scale: a bias+scale epilogue, no residual add. The add
        // itself still folds into the norm that reads it (the ResidualNorm pattern).
        assert_eq!(f.role(s[2]), StepRole::Epilogue { of: s[0] });
        assert_eq!(f.role(s[3]), StepRole::Absorbed { into: s[4] });
        let shape = f.driven(s[0]);
        assert!(matches!(
            shape,
            [Fusion {
                shape: FusedShape::MatvecEpilogue { add: None, .. },
                ..
            }]
        ));

        // A bias alone, read by a step no gated fold takes: its epilogue. Read by a gated
        // activation, it stays: the gated folds take the matmul whole.
        let read_by = |reader: ArchOp| {
            vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                op(bias(), 1, vec![Op(0), Ext(1)]),
                op(reader, 1, vec![Op(1)]),
            ]
        };
        let (s, f) = fold(&src, weights(3), read_by(scale()), &[], &TABLE, ENDS);
        let (shape, role) = (f.driven(s[0]), f.role(s[1]));
        assert_eq!(role, StepRole::Absorbed { into: s[0] });
        assert!(matches!(
            shape,
            [Fusion {
                shape: FusedShape::MatvecEpilogue { add: None, .. },
                ..
            }]
        ));
        let gelu = SubOp::Elementwise(EwKind::Gelu);
        let (s, f) = fold(&src, weights(3), read_by(gelu), &[], &TABLE, ENDS);
        assert_eq!(f.role(s[1]), StepRole::Kept);
        assert!(f.driven(s[0]).is_empty());
    }

    #[test]
    fn a_residual_add_folds_into_its_first_reader_in_canonical_order() {
        let ops = || {
            vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                gemm(64, vec![Ext(0), Ext(1)]),
                op(ADD, 1, vec![Op(0), Op(1)]),
                norm(vec![Op(2), Ext(2)]),
                norm(vec![Op(2), Ext(3)]),
                op(MUL, 1, vec![Op(3), Op(4)]),
            ]
        };
        let src = [(1, 64), (64, 64), (1, 64), (1, 64)];
        // No canonical order: the first reader on the tape wins.
        let (s, f) = fold(&src, weights(4), ops(), &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[2]), StepRole::Absorbed { into: s[3] });
        assert_eq!(f.role(s[4]), StepRole::Kept);
        // The later reader comes first in canonical order: it wins, and the tape order does not.
        let (s, f) = fold(&src, weights(4), ops(), &[(3, 9), (4, 4)], &TABLE, SPLIT);
        assert_eq!(f.role(s[2]), StepRole::Absorbed { into: s[4] });
        assert_eq!(f.role(s[3]), StepRole::Kept);
        let residual = Fusion {
            kernel: Kern::Residual,
            shape: FusedShape::ResidualNorm { add: s[2] },
        };
        assert_eq!(f.role(s[4]), StepRole::Drives(&residual));
    }

    #[test]
    fn a_routing_folds_into_its_top_k_with_its_scores_as_epilogues() {
        use crate::subtile_ir::{NumExperts, RouterBundle, TopK};
        use std::num::NonZeroU32;
        let experts = NumExperts::new(NonZeroU32::new(16).expect("16 experts"));
        let k = TopK::new(NonZeroU32::new(2).expect("top 2"));
        let logits = |router| SubOp::RouterLogits { experts, router };
        let top_k = SubOp::RouteTopK { k };
        let src = [(1, 64), (16, 64)];
        // Gemma: sort, top-k, gather, scale, softmax, per-expert scale.
        let gemma = RouterBundle::Gemma;
        let ops = vec![
            op(logits(gemma), 1, vec![Ext(0), Ext(1)]),
            op(SubOp::RouteArgsort, 1, vec![Op(0)]),
            op(top_k, 1, vec![Op(1)]),
            op(SubOp::RouteGatherScores, 1, vec![Op(0), Op(2)]),
            op(SubOp::RouteScale { scale: 0.125 }, 1, vec![Op(3)]),
            op(SubOp::RouteSoftmax, 1, vec![Op(4)]),
            op(
                SubOp::RouteExpertScale { router: gemma },
                1,
                vec![Op(5), Op(2), Ext(1)],
            ),
            op(ADD, 1, vec![Op(6), Op(2)]),
        ];
        let (s, f) = fold(&src, weights(2), ops, &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[1]), StepRole::Absorbed { into: s[2] });
        for e in [3, 4, 5, 6] {
            assert_eq!(f.role(s[e]), StepRole::Epilogue { of: s[2] }, "step {e}");
        }
        let route = Fusion {
            kernel: Kern::Route,
            shape: FusedShape::Route {
                sort: s[1],
                pre: None,
                gather: s[3],
                tail: [Some(s[4]), Some(s[5]), Some(s[6]), None],
            },
        };
        assert_eq!(f.role(s[2]), StepRole::Drives(&route));
        // Qwen's shared-expert router: a softmax over every expert first, which the sort and the
        // gather alone read; the scores then renormalize.
        let shared = RouterBundle::SharedFused;
        let ops = vec![
            op(logits(shared), 1, vec![Ext(0), Ext(1)]),
            op(SubOp::RouteSoftmax, 1, vec![Op(0)]),
            op(SubOp::RouteArgsort, 1, vec![Op(1)]),
            op(top_k, 1, vec![Op(2)]),
            op(SubOp::RouteGatherScores, 1, vec![Op(1), Op(3)]),
            op(SubOp::RouteRenorm, 1, vec![Op(4)]),
            op(ADD, 1, vec![Op(5), Op(3)]),
        ];
        let (s, f) = fold(&src, weights(2), ops, &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[1]), StepRole::Absorbed { into: s[3] });
        assert_eq!(f.role(s[2]), StepRole::Absorbed { into: s[3] });
        let route = Fusion {
            kernel: Kern::Route,
            shape: FusedShape::Route {
                sort: s[2],
                pre: Some(s[1]),
                gather: s[4],
                tail: [None, Some(s[5]), None, None],
            },
        };
        assert_eq!(f.role(s[3]), StepRole::Drives(&route));
    }

    #[test]
    fn expert_projections_fold_into_their_activation_and_combine_only_when_read_once() {
        use crate::lower::ExpertWeight;
        use crate::subtile_ir::{ExpertBundle, ExpertProj, GatedAct, SharedExpertBound, TopK};
        let matmul = |proj, n, inputs| {
            let k = TopK::new(std::num::NonZeroU32::new(2).expect("two experts"));
            let weight =
                ExpertWeight::mint(crate::lower::test_schemes::uint_grouped(4, 64), 64, 64)
                    .unwrap();
            let bundle = ExpertBundle::SwitchGlu;
            op(
                SubOp::ExpertMatmul {
                    proj,
                    n,
                    k,
                    weight,
                    bundle,
                },
                1,
                inputs,
            )
        };
        let ops = |gate_read_again: bool| {
            let (gate, up, down) = (ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down);
            let act = SubOp::ExpertGatedAct {
                act: GatedAct::Gelu,
            };
            let combine = SubOp::ExpertCombine {
                hidden: 64,
                shared: SharedExpertBound(None),
            };
            let mut v = vec![
                matmul(gate, 32, vec![Ext(0), Ext(1), Ext(2)]),
                matmul(up, 32, vec![Ext(0), Ext(1), Ext(3)]),
                op(act, 1, vec![Op(0), Op(1)]),
                matmul(down, 64, vec![Op(2), Ext(1), Ext(4)]),
                op(SubOp::ExpertUnsort, 1, vec![Op(3), Ext(1)]),
                op(combine, 1, vec![Op(4), Ext(5)]),
            ];
            if gate_read_again {
                v.push(op(ADD, 1, vec![Op(5), Op(0)]));
            }
            v
        };
        let src = [(1, 64), (1, 2), (32, 64), (32, 64), (64, 32), (1, 2)];
        let (s, f) = fold(&src, weights(6), ops(false), &[], &TABLE, SPLIT);
        assert_eq!(
            f.absorbed().collect::<Vec<_>>(),
            [(s[0], s[2]), (s[1], s[2]), (s[3], s[5]), (s[4], s[5])]
        );
        let gated = Fusion {
            kernel: Kern::ExpertGated,
            shape: FusedShape::ExpertGated {
                gate: s[0],
                up: s[1],
            },
        };
        let combined = Fusion {
            kernel: Kern::ExpertCombined,
            shape: FusedShape::ExpertCombined {
                unsort: s[4],
                down: s[3],
            },
        };
        assert_eq!(f.role(s[2]), StepRole::Drives(&gated));
        assert_eq!(f.role(s[5]), StepRole::Drives(&combined));
        // A gate another step reads stays its own step, and so does the up it pairs with.
        let (s, f) = fold(&src, weights(6), ops(true), &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[0]), StepRole::Kept);
        assert_eq!(f.role(s[1]), StepRole::Kept);
        assert_eq!(f.role(s[2]), StepRole::Kept);
        assert_eq!(f.role(s[5]), StepRole::Drives(&combined));
    }

    #[test]
    fn an_ungated_experts_one_projection_folds_into_its_activation() {
        use crate::lower::ExpertWeight;
        use crate::subtile_ir::{ExpertBundle, ExpertProj, SharedExpertBound, TopK, UngatedAct};
        let k = TopK::new(std::num::NonZeroU32::new(2).expect("two experts"));
        let matmul = |proj, n, inputs| {
            let (weight, bundle) = (
                ExpertWeight::mint(crate::lower::test_schemes::uint_grouped(4, 64), 64, 64)
                    .unwrap(),
                ExpertBundle::SharedFused,
            );
            op(
                SubOp::ExpertMatmul {
                    proj,
                    n,
                    k,
                    weight,
                    bundle,
                },
                1,
                inputs,
            )
        };
        let ops = |fc1_read_again: bool| {
            let act = SubOp::ExpertAct {
                act: UngatedAct::Relu2,
            };
            let combine = SubOp::ExpertCombine {
                hidden: 64,
                shared: SharedExpertBound(None),
            };
            let mut v = vec![
                matmul(ExpertProj::Up, 32, vec![Ext(0), Ext(1), Ext(2)]),
                op(act, 1, vec![Op(0)]),
                matmul(ExpertProj::Down, 64, vec![Op(1), Ext(1), Ext(2)]),
                op(SubOp::ExpertUnsort, 1, vec![Op(2), Ext(1)]),
                op(combine, 1, vec![Op(3), Ext(3)]),
            ];
            if fc1_read_again {
                v.push(op(ADD, 1, vec![Op(4), Op(0)]));
            }
            v
        };
        let src = [(1, 64), (1, 2), (96, 64), (1, 2)];
        let (s, f) = fold(&src, weights(4), ops(false), &[], &TABLE, SPLIT);
        let ungated = Fusion {
            kernel: Kern::ExpertUngated,
            shape: FusedShape::ExpertUngated { up: s[0] },
        };
        assert_eq!(f.role(s[0]), StepRole::Absorbed { into: s[1] });
        assert_eq!(f.role(s[1]), StepRole::Drives(&ungated));
        assert_eq!(f.role(s[2]), StepRole::Absorbed { into: s[4] });
        // An fc1 another step reads stays its own step.
        let (s, f) = fold(&src, weights(4), ops(true), &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[0]), StepRole::Kept);
        assert_eq!(f.role(s[1]), StepRole::Kept);
    }

    /// Nemotron-H's routing: the sigmoid + correction bias pre, the gather, the renorm, then the
    /// routed scaling factor — a scale AFTER the renorm (before it the renorm would cancel it),
    /// the tail's last stage.
    #[test]
    fn a_scale_after_the_renorm_is_the_routings_last_epilogue() {
        use crate::subtile_ir::{NumExperts, RouterBundle, TopK};
        use std::num::NonZeroU32;
        let experts = NumExperts::new(NonZeroU32::new(16).expect("16 experts"));
        let k = TopK::new(NonZeroU32::new(2).expect("top 2"));
        let router = RouterBundle::SharedFused;
        let ops = vec![
            op(
                SubOp::RouterLogits { experts, router },
                1,
                vec![Ext(0), Ext(1)],
            ),
            op(SubOp::RouteSigmoidBias { router }, 1, vec![Op(0), Ext(1)]),
            op(SubOp::RouteArgsort, 1, vec![Op(1)]),
            op(SubOp::RouteTopK { k }, 1, vec![Op(2)]),
            op(SubOp::RouteGatherScores, 1, vec![Op(1), Op(3)]),
            op(SubOp::RouteRenorm, 1, vec![Op(4)]),
            op(SubOp::RouteScale { scale: 2.5 }, 1, vec![Op(5)]),
            op(ADD, 1, vec![Op(6), Op(3)]),
        ];
        let (s, f) = fold(&[(1, 64), (16, 64)], weights(2), ops, &[], &TABLE, SPLIT);
        for e in [4, 5, 6] {
            assert_eq!(f.role(s[e]), StepRole::Epilogue { of: s[3] }, "step {e}");
        }
        let route = Fusion {
            kernel: Kern::Route,
            shape: FusedShape::Route {
                sort: s[2],
                pre: Some(s[1]),
                gather: s[4],
                tail: [None, Some(s[5]), None, Some(s[6])],
            },
        };
        assert_eq!(f.role(s[3]), StepRole::Drives(&route));
    }

    #[test]
    fn projections_fold_into_a_gated_activation_only_when_the_model_says_so() {
        let ops = || {
            vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                gemm(64, vec![Ext(0), Ext(2)]),
                op(SubOp::Elementwise(EwKind::Gelu), 1, vec![Op(0)]),
                op(MUL, 1, vec![Op(2), Op(1)]),
                gemm(64, vec![Op(3), Ext(3)]),
            ]
        };
        let src = [(1, 64), (64, 64), (64, 64), (64, 64)];
        let (s, split) = fold(&src, weights(4), ops(), &[], &TABLE, SPLIT);
        let fused = ModelFoldFacts {
            fold_projections: true,
            matvec_ends: false,
            matvec_norms: false,
            row_programs: false,
            hidden_out: false,
        };
        let (_, joined) = fold(&src, weights(4), ops(), &[], &TABLE, fused);
        assert_eq!(split.absorbed().collect::<Vec<_>>(), [(s[2], s[3])]);
        assert_eq!(
            joined.absorbed().collect::<Vec<_>>(),
            [(s[0], s[3]), (s[1], s[3]), (s[2], s[3])]
        );
        let kernel = |f: &TapeFolds<Kern>| match f.role(s[3]) {
            StepRole::Drives(f) => Some(f.kernel),
            _ => None,
        };
        assert_eq!(kernel(&split), Some(Kern::GeluSplit));
        assert_eq!(kernel(&joined), Some(Kern::GeluFused));
    }

    #[test]
    fn a_centred_norm_writes_its_bias_as_an_epilogue_only_when_the_norm_has_one_reader() {
        let ops = |extra_reader: bool| {
            let mut v = vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                op(SubOp::Mean, 1, vec![Op(0)]),
                op(SubOp::Elementwise(EwKind::Sub), 1, vec![Op(0), Op(1)]),
                norm(vec![Op(2), Ext(2)]),
                op(SubOp::Elementwise(EwKind::BiasAdd), 1, vec![Op(3), Ext(3)]),
            ];
            let tail = if extra_reader {
                op(MUL, 1, vec![Op(4), Op(3)])
            } else {
                gemm(64, vec![Op(4), Ext(1)])
            };
            v.push(tail);
            v
        };
        let src = [(1, 64), (64, 64), (1, 64), (1, 64)];
        let (s, f) = fold(&src, weights(4), ops(false), &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[4]), StepRole::Epilogue { of: s[3] });
        let centred = |kernel, bias| Fusion {
            kernel,
            shape: FusedShape::CentredNorm {
                sub: s[2],
                mean: s[1],
                bias,
            },
        };
        let biased = centred(Kern::CentredBiased, Some(s[4]));
        assert_eq!(f.role(s[3]), StepRole::Drives(&biased));
        // The colourer sees the sub and the mean absorbed, and the bias as a step of its own.
        let facts = f.fold_facts();
        assert_eq!(
            facts.absorbed.into_iter().collect::<Vec<_>>(),
            [(s[1], s[3]), (s[2], s[3])]
        );
        let (s, f) = fold(&src, weights(4), ops(true), &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[4]), StepRole::Kept);
        let plain = centred(Kern::Centred, None);
        assert_eq!(f.role(s[3]), StepRole::Drives(&plain));
    }

    /// Q/K/V projections; per-head gain-normed Q and K back to rows; V unit-normed per head
    /// (Gemma's sliding `v_norm`: split into its heads, normed, flattened back); the query rotation
    /// and the K/V rope. `tail` reads the rope and the rotation, and the normed V when `v_read_again`
    /// holds.
    fn rope_ops(v_read_again: bool) -> Vec<OpDesc> {
        // The per-head views as the bridge mints them: `desc.m` is the TOKEN count (1, decode —
        // the bridge never rescales it through a view), the row scale rides the Reshape payload
        // and the tensors it registers. A view `Times(heads)` takes `[1, heads·hd]` to
        // `[heads, hd]`; the flatten-back is `Times(1)` back to the flat row.
        let view = |heads, cols, x| {
            let rows = RowScale::Times(std::num::NonZeroU32::new(heads).unwrap());
            op(SubOp::Reshape { rows, cols }, 1, vec![Op(x)])
        };
        let head_dim = HeadDim::new(64);
        let mut v = vec![
            gemm(128, vec![Ext(0), Ext(1)]),
            gemm(128, vec![Ext(0), Ext(2)]),
            gemm(128, vec![Ext(0), Ext(3)]),
            view(2, 64, 0),
            op(RMS, 1, vec![Op(3), Ext(4)]),
            view(1, 128, 4),
            op(SubOp::rope_rotate(head_dim), 1, vec![Op(5), Ext(6), Ext(7)]),
            view(2, 64, 1),
            op(RMS, 1, vec![Op(7), Ext(5)]),
            view(1, 128, 8),
            view(2, 64, 2),
            op(SubOp::RmsNormUnit { eps: 1e-6 }, 1, vec![Op(10)]),
            view(1, 128, 11),
            op(
                SubOp::rope_append(
                    one_layer_attention(256, 64, 64),
                    crate::subtile_ir::RopeClass::Base,
                    0,
                    AttnMask::Causal,
                    RopeFormTag::NeoX,
                ),
                1,
                vec![Op(9), Ext(6), Ext(7), Op(12), Ext(8), Ext(9)],
            ),
            op(ADD, 1, vec![Op(6), Op(13)]),
        ];
        if v_read_again {
            v.push(op(MUL, 1, vec![Op(14), Op(12)]));
        }
        v
    }

    fn rope_fold(v_read_again: bool, table: &FusionTable<Kern>) -> (Vec<SlotId>, TapeFolds<Kern>) {
        rope_fold_of(rope_ops(v_read_again), table)
    }

    fn rope_fold_of(ops: Vec<OpDesc>, table: &FusionTable<Kern>) -> (Vec<SlotId>, TapeFolds<Kern>) {
        let src = [
            (1, 128),
            (128, 128),
            (128, 128),
            (128, 128),
            (1, 64),
            (1, 64),
            (1, 64),
            (1, 64),
            (8, 128),
            (8, 128),
        ];
        let mut bindings = weights(6);
        bindings[0] = SourceBinding::EmbeddedHidden;
        bindings.extend([
            SourceBinding::Cos { local: false },
            SourceBinding::Sin { local: false },
            SourceBinding::PrefixK { layer: 0 },
            SourceBinding::PrefixV { layer: 0 },
        ]);
        fold(&src, bindings, ops, &[], table, SPLIT)
    }

    #[test]
    fn a_rope_folds_its_norms_only_when_its_v_is_a_single_reader_per_head_unit_norm() {
        let (s, f) = rope_fold(false, &TABLE);
        let normed = Fusion {
            kernel: Kern::NormedRope,
            shape: FusedShape::NormedRope {
                // The per-head views survive as the raw operands; the gains are the norms' weights.
                q: s[3],
                k: s[7],
                v: s[2],
                q_gain: Some(StepOperand {
                    step: s[4],
                    operand: OperandIx(1),
                }),
                k_gain: Some(StepOperand {
                    step: s[8],
                    operand: OperandIx(1),
                }),
            },
        };
        assert_eq!(f.role(s[13]), StepRole::Drives(&normed));
        for folded in [4, 5, 6, 8, 9, 10, 11, 12] {
            assert_eq!(f.role(s[folded]), StepRole::Absorbed { into: s[13] });
        }
        assert_eq!(
            f.fold_facts().normed_rope.into_iter().collect::<Vec<_>>(),
            [s[13]]
        );

        // A second reader of the normed V blocks the fold; the rotation still pairs with the rope.
        let (s, f) = rope_fold(true, &TABLE);
        let paired = Fusion {
            kernel: Kern::Rope,
            shape: FusedShape::Sibling { sibling: s[6] },
        };
        assert_eq!(f.role(s[13]), StepRole::Drives(&paired));
        assert_eq!(f.role(s[12]), StepRole::Kept);
        assert!(f.fold_facts().normed_rope.is_empty());

        // Unless the table declares that reader's operand is not dataflow.
        const V_NOT_READ: FusionTable<Kern> = FusionTable {
            counted: &[CountedOperands {
                kind: SubOpKind::Mul,
                before: OperandIx(1),
            }],
            sweeps: SWEEPS,
            rows: None,
        };
        let (s, f) = rope_fold(true, &V_NOT_READ);
        assert_eq!(f.role(s[12]), StepRole::Absorbed { into: s[13] });
    }

    /// A unit norm over V's whole row of several heads is not what the kernel computes (it norms
    /// each head), so the rope never folds it: the norm stays a step of its own and the rope only
    /// pairs with the rotation.
    #[test]
    fn a_rope_never_folds_a_unit_norm_of_v_wider_than_its_head() {
        let mut ops = rope_ops(false);
        // The view, the norm and the flatten (10..=12) become one unit norm over the projection;
        // the rope and the tail move to 11 and 12.
        let (_, _, mut rope, mut tail) = (
            ops.remove(11),
            ops.remove(11),
            ops.remove(11),
            ops.remove(11),
        );
        ops[10] = op(SubOp::RmsNormUnit { eps: 1e-6 }, 1, vec![Op(2)]);
        rope.inputs[3] = Op(10);
        ops.push(rope);
        tail.inputs = vec![Op(6), Op(11)];
        ops.push(tail);
        let (s, f) = rope_fold_of(ops, &TABLE);
        let paired = Fusion {
            kernel: Kern::Rope,
            shape: FusedShape::Sibling { sibling: s[6] },
        };
        assert_eq!(f.role(s[11]), StepRole::Drives(&paired));
        assert_eq!(f.role(s[10]), StepRole::Kept);
        assert!(f.fold_facts().normed_rope.is_empty());
    }

    /// A unit norm over V's whole row folds when that row is one head: a class of one kv head
    /// (Gemma's global V), whose row the kernel's per-head norm covers exactly.
    #[test]
    fn a_rope_folds_a_whole_row_unit_norm_of_a_one_head_v() {
        let mut ops = rope_ops(false);
        let (_, _, mut rope, mut tail) = (
            ops.remove(11),
            ops.remove(11),
            ops.remove(11),
            ops.remove(11),
        );
        ops[10] = op(SubOp::RmsNormUnit { eps: 1e-6 }, 1, vec![Op(2)]);
        // One kv head of 128 lanes: V's whole row is its head.
        rope.op = SubOp::rope_append(
            one_layer_attention(256, 128, 128),
            crate::subtile_ir::RopeClass::Base,
            0,
            AttnMask::Causal,
            RopeFormTag::NeoX,
        );
        rope.inputs[3] = Op(10);
        ops.push(rope);
        tail.inputs = vec![Op(6), Op(11)];
        ops.push(tail);
        let (s, f) = rope_fold_of(ops, &TABLE);
        assert_eq!(f.role(s[10]), StepRole::Absorbed { into: s[11] });
        assert_eq!(
            f.fold_facts().normed_rope.into_iter().collect::<Vec<_>>(),
            [s[11]]
        );
    }

    /// A coded KV writer folds the codec's K and V encodes after it into the command its own
    /// fold made — and only encodes of its own expansion.
    #[test]
    fn a_kv_writer_folds_its_own_codec_encodes_into_its_command() {
        let mut input = one_layer_input_shaped(256, 64, 512, 64);
        input.ops.iter_mut().for_each(|od| od.m = Extent::lit(1));
        let lowered = front_end_lowered(input);
        let mut l = expand_kv_codec(&lowered, &INT8_SHAPED_CODEC).expect("expands");
        let at = |name| l.input.ops.iter().position(|od| od.op.name() == name);
        let (rotate, writer) = (at("RopeRotate").unwrap(), at("RopeAppend").unwrap());
        let (k, v) = (writer + 1, writer + 2);
        let (s, f) = fold_lowered(&l, &TABLE, SPLIT);
        let paired = Fusion {
            kernel: Kern::Rope,
            shape: FusedShape::Sibling { sibling: s[rotate] },
        };
        let encoded = Fusion {
            kernel: Kern::Encoded,
            shape: FusedShape::Encoded { k: s[k], v: s[v] },
        };
        assert_eq!(f.driven(s[writer]), [paired, encoded]);
        assert_eq!(f.role(s[writer]), StepRole::Drives(&encoded));
        for e in [k, v] {
            assert_eq!(f.role(s[e]), StepRole::Absorbed { into: s[writer] });
        }

        // A V encode some other construct expanded is not the writer's: neither encode folds.
        let elsewhere = ExpansionId(u32::MAX);
        l.op_expansion[v] = Some(Expansion {
            id: elsewhere,
            guard: None,
        });
        let (s, f) = fold_lowered(&l, &TABLE, SPLIT);
        assert_eq!(f.driven(s[writer]), [paired]);
        for e in [k, v] {
            assert_eq!(f.role(s[e]), StepRole::Kept);
        }
    }

    /// A one-row step's coded attention — its decode twin — absorbs the KV writer its query comes
    /// out of, with every fold the writer made; its not-decode anchor, which never runs on a
    /// one-row step, stays. A two-row step folds nothing, nor does a writer with a fold the target
    /// does not list.
    #[test]
    fn a_one_row_decode_attention_absorbs_its_kv_writer() {
        const ROPED: &[&[FoldPattern<Kern>]] = &[
            SWEEPS[0],
            SWEEPS[1],
            SWEEPS[2],
            &[FoldPattern::RopedAttention {
                attention: SubOpKind::AttnPackedKv,
                rope: SubOpKind::RopeAppend,
                writers: &[Kern::Rope, Kern::Encoded],
                values: scratchy_ir::model_facts::ValuesAt::OwnStore,
                kernel: Kern::RopedAttention,
            }],
        ];
        const TABLE_ROPED: FusionTable<Kern> = FusionTable {
            counted: &[],
            sweeps: ROPED,
            rows: None,
        };
        const PLAIN_ONLY: FusionTable<Kern> = FusionTable {
            counted: &[],
            sweeps: &[
                SWEEPS[0],
                SWEEPS[1],
                SWEEPS[2],
                &[FoldPattern::RopedAttention {
                    attention: SubOpKind::AttnPackedKv,
                    rope: SubOpKind::RopeAppend,
                    writers: &[Kern::Rope],
                    values: scratchy_ir::model_facts::ValuesAt::OwnStore,
                    kernel: Kern::RopedAttention,
                }],
            ],
            rows: None,
        };
        let coded = |m: u32| {
            let mut input = one_layer_input_shaped(256, 64, 512, 64);
            input.ops.iter_mut().for_each(|od| od.m = Extent::lit(m));
            // The activation and its rotary rows: one per token.
            for x in [0, 5, 6] {
                input.sources[x].rows = Extent::lit(m);
            }
            expand_kv_codec(&front_end_lowered(input), &INT8_SHAPED_CODEC).expect("expands")
        };
        let l = coded(1);
        let at = |name| l.input.ops.iter().position(|od| od.op.name() == name);
        let (writer, twin) = (at("RopeAppend").unwrap(), at("AttnPackedKv").unwrap());
        let anchor = at("AttnDecode").unwrap();
        let (s, f) = fold_lowered(&l, &TABLE_ROPED, SPLIT);
        let roped = Fusion {
            kernel: Kern::RopedAttention,
            shape: FusedShape::RopedAttention { writer: s[writer] },
        };
        assert_eq!(f.role(s[twin]), StepRole::Drives(&roped));
        assert_eq!(f.role(s[writer]), StepRole::Absorbed { into: s[twin] });
        assert_eq!(
            f.driven(s[writer]).len(),
            2,
            "the writer's own folds stay recorded"
        );
        assert_eq!(f.role(s[anchor]), StepRole::Kept);

        let (s, f) = fold_lowered(&coded(2), &TABLE_ROPED, SPLIT);
        assert_eq!(f.role(s[twin]), StepRole::Kept);
        assert!(matches!(f.role(s[writer]), StepRole::Drives(_)));

        let (s, f) = fold_lowered(&l, &PLAIN_ONLY, SPLIT);
        assert_eq!(f.role(s[twin]), StepRole::Kept);
        assert!(matches!(f.role(s[writer]), StepRole::Drives(_)));
    }

    /// The values-in-keys class a [`values_in_keys_ops`] layer attends with: two query heads over
    /// one key
    /// row of 64 value lanes then a rot window of 16 lanes.
    fn values_in_keys_attention(
        values: scratchy_ir::model_facts::Values,
    ) -> scratchy_ir::model_facts::Attention {
        use scratchy_ir::model_facts::{
            BlockSize, KvHeads, QueryHeads, RotDim, RotStart, RotWindow,
        };
        let class = scratchy_ir::model_facts::HeadGeometry::new(
            QueryHeads::new(2),
            KvHeads::new(1),
            HeadDim::new(80),
            RotDim::new(16),
            BlockSize::new(16),
        )
        .with_values(values)
        .with_rot(RotWindow::new(RotStart::new(64), RotDim::new(16)));
        scratchy_ir::model_facts::Attention::new(
            class,
            class,
            scratchy_ir::model_facts::AttnScale::new(0.125),
            None,
            None,
            Some(scratchy_ir::model_facts::Rope::new(
                scratchy_ir::model_facts::RopePairing::Standard,
                None,
            )),
        )
    }

    /// A values-in-keys attention layer as a front end states it: a query of two 32-lane heads,
    /// each its 16 un-rotated lanes then its 16-lane rot window; each head's un-rotated lanes taken
    /// through a per-head matmul to the key row's 64 value lanes (op 2) beside its rot window
    /// (op 3); a key row of the 64 value lanes (op 6) then the rot window (op 7), written by the
    /// rope's KV writer (op 9); the attention (op 10); and a per-head matmul of each head's 64
    /// value lanes to 32 (op 11), the attention's one reader.
    fn values_in_keys_ops(values: scratchy_ir::model_facts::Values) -> Vec<OpDesc> {
        let attention = values_in_keys_attention(values);
        let heads = scratchy_ir::model_facts::QueryHeads::new(2);
        let per_head = |cols, x| {
            let rows = RowScale::Times(std::num::NonZeroU32::new(2).unwrap());
            op(SubOp::Reshape { rows, cols }, 1, vec![Op(x)])
        };
        let head_matmul = |k, n, inputs| {
            let weight = GemmWeight::DENSE;
            op(
                SubOp::HeadMatmul {
                    heads,
                    k,
                    n,
                    weight,
                },
                1,
                inputs,
            )
        };
        vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            per_head(32, 0),
            head_matmul(16, 128, vec![Op(1), Ext(2)]),
            op(
                SubOp::SliceCols {
                    offset: 16,
                    cols: 16,
                },
                1,
                vec![Op(1)],
            ),
            op(
                SubOp::Concat {
                    left: 64,
                    right: 16,
                },
                1,
                vec![Op(2), Op(3)],
            ),
            op(
                SubOp::rope_rotate(HeadDim::new(80)),
                1,
                vec![Op(4), Ext(3), Ext(4)],
            ),
            gemm(64, vec![Ext(0), Ext(5)]),
            gemm(16, vec![Ext(0), Ext(6)]),
            op(
                SubOp::Concat {
                    left: 64,
                    right: 16,
                },
                1,
                vec![Op(6), Op(7)],
            ),
            op(
                SubOp::rope_append(
                    attention,
                    crate::subtile_ir::RopeClass::Base,
                    0,
                    AttnMask::Causal,
                    RopeFormTag::NeoX,
                ),
                1,
                vec![Op(8), Ext(3), Ext(4), Op(6), Ext(7), Ext(8)],
            ),
            op(
                SubOp::attn_decode(attention, 1, AttnMask::Causal),
                1,
                vec![Op(5), Ext(7), Ext(8), Op(9), Op(6)],
            ),
            head_matmul(64, 64, vec![Op(10), Ext(9)]),
        ]
    }

    const KEY_LEADING: scratchy_ir::model_facts::Values =
        scratchy_ir::model_facts::Values::KeyLeading(scratchy_ir::model_facts::ValueDim::new(64));

    /// A values-in-keys layer's own rows decompress through its two per-head matmuls, at the
    /// widths
    /// its ops state and the pairing its rope states.
    #[test]
    fn a_values_in_keys_attentions_decompression_reads_its_layer() {
        use scratchy_ir::model_facts::{RopePairing, RotDim, ValueDim};
        let ops = values_in_keys_ops(KEY_LEADING);
        let d = Decompression::of(&ops, 10).expect("the layer decompresses");
        assert_eq!((d.query, d.embed, d.unembed), (0, 2, 11));
        assert_eq!(
            d.widths(),
            OwnRowsWidths {
                heads: scratchy_ir::model_facts::QueryHeads::new(2),
                key_values: ValueDim::new(64),
                unrotated: UnrotatedLanes::new(16),
                rot: RotDim::new(16),
                value: ValueDim::new(32),
                pairing: RopePairing::Standard,
            }
        );
        assert_eq!(d.widths().head().get(), 32);
        // Only an attention op is one.
        assert_eq!(Decompression::of(&ops, 9), None);
    }

    /// A layer whose values have their own store, whose query a later op reads again, or whose
    /// attention two ops read has no decompression.
    #[test]
    fn a_values_in_keys_attention_without_the_forms_layer_has_no_decompression() {
        let own =
            scratchy_ir::model_facts::Values::Own(scratchy_ir::model_facts::ValueDim::new(64));
        assert_eq!(Decompression::of(&values_in_keys_ops(own), 10), None);

        let mut read_again = values_in_keys_ops(KEY_LEADING);
        read_again.push(op(ADD, 1, vec![Op(11), Op(0)]));
        assert_eq!(Decompression::of(&read_again, 10), None);

        let mut two_readers = values_in_keys_ops(KEY_LEADING);
        two_readers.push(op(ADD, 1, vec![Op(10), Op(10)]));
        assert_eq!(Decompression::of(&two_readers, 10), None);
    }

    /// Decompressing pays past the rows where the saved multiply-adds pass the decompression's:
    /// `(rows + 1) * (2 * 64 - 48) > 2 * 64 * 48`, so from 76 rows. The form takes it past its
    /// own rows too, and only where its tables hold the weights' format and the head.
    #[test]
    fn own_rows_decompress_where_they_pay_past_the_forms_rows() {
        let d = Decompression::of(&values_in_keys_ops(KEY_LEADING), 10).expect("decompresses");
        let rows = StepRows::new;
        assert!(!d.pays(rows(75)));
        assert!(d.pays(rows(76)));
        let form = OwnRowsForm {
            rows_past: rows(100),
            head_dims: &[64, 32],
            lanes: DecompressionLanes::new(16),
            formats: &[Row::DENSE],
        };
        assert!(!form.decompresses(&d, rows(100)));
        assert!(form.decompresses(&d, rows(101)));
        let past_pay = OwnRowsForm {
            rows_past: rows(1),
            ..form
        };
        assert!(!past_pay.decompresses(&d, rows(75)));
        assert!(past_pay.decompresses(&d, rows(76)));
        let ops = values_in_keys_ops(KEY_LEADING);
        let decompressed = past_pay.decompressed(&ops, rows(76));
        assert_eq!(decompressed.len(), ops.len());
        assert!(
            decompressed
                .iter()
                .enumerate()
                .all(|(i, d)| *d == (i == 10))
        );
        assert!(!past_pay.decompressed(&ops, rows(75)).contains(&true));
        assert_eq!(
            form.takes(&d),
            Some(OwnRowsTaken {
                keys: TableRow(0),
                values: TableRow(0),
                head: TableRow(1),
            })
        );
        // No instantiated head as wide; lanes that do not tile the widths; no format.
        assert_eq!(
            OwnRowsForm {
                head_dims: &[64],
                ..form
            }
            .takes(&d),
            None
        );
        let lanes = DecompressionLanes::new(32);
        assert_eq!(OwnRowsForm { lanes, ..form }.takes(&d), None);
        assert_eq!(
            OwnRowsForm {
                formats: &[E4M3_PER_CHANNEL_ROW],
                ..form
            }
            .takes(&d),
            None
        );
    }

    const CONCAT_PARTS: FusionTable<Kern> = FusionTable {
        counted: &[],
        sweeps: &[&[FoldPattern::ConcatParts {
            kernel: Kern::Concat,
        }]],
        rows: None,
    };

    /// A concat's part a per-head view makes of a per-head matmul, one head a row, is written by
    /// the matmul in place; a column window of a wider row is copied from that row; anything else
    /// is copied from the concat's operand. A part another op also reads stays its own.
    #[test]
    fn a_concats_parts_land_in_place_where_their_producers_are_its_alone() {
        let heads = scratchy_ir::model_facts::QueryHeads::new(2);
        let per_head = |cols, x| {
            let rows = RowScale::Times(std::num::NonZeroU32::new(2).unwrap());
            op(SubOp::Reshape { rows, cols }, 1, vec![Op(x)])
        };
        let weight = GemmWeight::DENSE;
        let layer = |sliced_read_again: bool| {
            let mut ops = vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                per_head(32, 0),
                op(
                    SubOp::HeadMatmul {
                        heads,
                        k: 16,
                        n: 128,
                        weight,
                    },
                    1,
                    vec![Op(1), Ext(2)],
                ),
                per_head(64, 2),
                op(
                    SubOp::SliceCols {
                        offset: 16,
                        cols: 16,
                    },
                    1,
                    vec![Op(1)],
                ),
                op(
                    SubOp::Concat {
                        left: 64,
                        right: 16,
                    },
                    1,
                    vec![Op(3), Op(4)],
                ),
                gemm(64, vec![Ext(0), Ext(3)]),
                gemm(16, vec![Ext(0), Ext(4)]),
                op(
                    SubOp::Concat {
                        left: 64,
                        right: 16,
                    },
                    1,
                    vec![Op(6), Op(7)],
                ),
            ];
            if sliced_read_again {
                ops.push(op(ADD, 1, vec![Op(4), Op(4)]));
            }
            ops
        };
        let src = [(1, 32), (32, 64), (32, 64), (32, 64), (32, 16)];
        let (s, f) = fold(&src, weights(5), layer(false), &[], &CONCAT_PARTS, SPLIT);
        let parts = |parts| Fusion {
            kernel: Kern::Concat,
            shape: FusedShape::ConcatParts { parts },
        };
        assert_eq!(
            f.driven(s[5]),
            [parts([
                ConcatPart::Written { by: s[2] },
                ConcatPart::Sliced { slice: s[4] },
            ])]
        );
        for folded in [2, 3, 4] {
            assert_eq!(f.role(s[folded]), StepRole::Absorbed { into: s[5] });
        }
        // Parts that neither a per-head matmul writes nor a column window takes: no fold.
        assert_eq!(f.role(s[8]), StepRole::Kept);
        assert_eq!(f.role(s[6]), StepRole::Kept);

        let (s, f) = fold(&src, weights(5), layer(true), &[], &CONCAT_PARTS, SPLIT);
        assert_eq!(
            f.driven(s[5]),
            [parts([
                ConcatPart::Written { by: s[2] },
                ConcatPart::Copied
            ])]
        );
        assert_eq!(f.role(s[4]), StepRole::Kept);
    }

    /// An absorbed values-in-keys layer: the query rows' leading lanes through a per-head matmul
    /// then
    /// their rot window (op 5, read through a per-token view by the rotation, op 7); the key row a
    /// norm of a projection's leading lanes then the projection's rot window (op 12), its values
    /// the norm's rows, the KV writer's (op 13).
    fn absorbed_layer_ops() -> Vec<OpDesc> {
        let attention = values_in_keys_attention(KEY_LEADING);
        let heads = scratchy_ir::model_facts::QueryHeads::new(2);
        let two = std::num::NonZeroU32::new(2).unwrap();
        let view = |rows, cols, m, x| op(SubOp::Reshape { rows, cols }, m, vec![Op(x)]);
        let slice = |offset, cols, x| op(SubOp::SliceCols { offset, cols }, 1, vec![Op(x)]);
        let concat = |a, b| {
            op(
                SubOp::Concat {
                    left: 64,
                    right: 16,
                },
                1,
                vec![Op(a), Op(b)],
            )
        };
        let head_matmul = |k, n, inputs| {
            let weight = GemmWeight::DENSE;
            op(
                SubOp::HeadMatmul {
                    heads,
                    k,
                    n,
                    weight,
                },
                1,
                inputs,
            )
        };
        vec![
            gemm(64, vec![Ext(0), Ext(1)]),
            view(RowScale::Times(two), 32, 1, 0),
            head_matmul(16, 128, vec![Op(1), Ext(2)]),
            view(RowScale::Times(two), 64, 1, 2),
            slice(16, 16, 1),
            concat(3, 4),
            view(RowScale::Over(two), 160, 2, 5),
            op(
                SubOp::rope_rotate(HeadDim::new(80)),
                1,
                vec![Op(6), Ext(3), Ext(4)],
            ),
            gemm(80, vec![Ext(0), Ext(5)]),
            slice(0, 64, 8),
            norm(vec![Op(9), Ext(6)]),
            slice(64, 16, 8),
            concat(10, 11),
            op(
                SubOp::rope_append(
                    attention,
                    crate::subtile_ir::RopeClass::Base,
                    0,
                    AttnMask::Causal,
                    RopeFormTag::NeoX,
                ),
                1,
                vec![Op(12), Ext(3), Ext(4), Op(10), Ext(7), Ext(8)],
            ),
            op(
                SubOp::attn_decode(attention, 1, AttnMask::Causal),
                1,
                vec![Op(7), Ext(7), Ext(8), Op(13), Op(10)],
            ),
            head_matmul(64, 64, vec![Op(14), Ext(9)]),
        ]
    }

    /// Every part of an absorbed layer's query and key rows lands in place: the per-head matmul
    /// and the norm write their windows (the norm reading its projection's window in place), and
    /// each rot window is the rope's to copy in. None takes a buffer of its own; the norm's
    /// values operand, which the writer does not read, is no reader.
    #[test]
    fn an_absorbed_layers_rows_land_in_place() {
        let table = FusionTable {
            counted: &[CountedOperands {
                kind: SubOpKind::AttnDecode,
                before: OperandIx(1),
            }],
            ..CONCAT_PARTS
        };
        let src = [
            (1, 32),
            (32, 64),
            (2, 128),
            (1, 8),
            (1, 8),
            (32, 80),
            (1, 64),
            (16, 80),
            (16, 80),
            (2, 32),
        ];
        let (s, f) = fold(&src, weights(10), absorbed_layer_ops(), &[], &table, SPLIT);
        let parts = |parts| Fusion {
            kernel: Kern::Concat,
            shape: FusedShape::ConcatParts { parts },
        };
        assert_eq!(
            f.driven(s[5]),
            [parts([
                ConcatPart::Written { by: s[2] },
                ConcatPart::Rotated {
                    slice: s[4],
                    by: s[7]
                },
            ])]
        );
        assert_eq!(
            f.driven(s[12]),
            [parts([
                ConcatPart::Normed {
                    norm: s[10],
                    read: Some(s[9])
                },
                ConcatPart::Rotated {
                    slice: s[11],
                    by: s[13]
                },
            ])]
        );
        assert_eq!(f.role(s[4]), StepRole::Absorbed { into: s[7] });
        assert_eq!(f.role(s[11]), StepRole::Absorbed { into: s[13] });
        for absorbed in [2, 3, 9, 10] {
            assert_eq!(
                f.role(s[absorbed]),
                StepRole::Absorbed {
                    into: s[if absorbed < 5 { 5 } else { 12 }]
                }
            );
        }
        let windows = f.fold_facts().windows;
        let expected = [(2, 5), (4, 5), (9, 8), (10, 12), (11, 12)];
        assert_eq!(
            windows,
            expected.iter().map(|&(a, o)| (s[a], s[o])).collect()
        );
    }

    #[test]
    fn a_scaled_norm_add_folds_only_with_a_weight_to_scale_by() {
        let ops = || {
            vec![
                gemm(64, vec![Ext(0), Ext(1)]),
                norm(vec![Op(0), Ext(2)]),
                op(ADD, 1, vec![Op(1), Ext(0)]),
                op(SubOp::ScalarWeightMul, 1, vec![Op(2), Ext(3)]),
                gemm(64, vec![Op(3), Ext(1)]),
            ]
        };
        let src = [(1, 64), (64, 64), (1, 64), (1, 1)];
        let mut bindings = weights(4);
        bindings[0] = SourceBinding::EmbeddedHidden;
        let (s, f) = fold(&src, bindings.clone(), ops(), &[], &TABLE, SPLIT);
        let at = |j: usize, k| StepOperand {
            step: s[j],
            operand: OperandIx(k),
        };
        let scaled = Fusion {
            kernel: Kern::NormAddScale,
            shape: FusedShape::NormAddScale {
                add: s[2],
                norm: s[1],
                delta: s[0],
                residual: at(2, 1),
                gain: at(1, 1),
                scale: at(3, 1),
            },
        };
        assert_eq!(f.role(s[3]), StepRole::Drives(&scaled));
        assert_eq!(f.role(s[1]), StepRole::Absorbed { into: s[3] });
        assert_eq!(f.role(s[2]), StepRole::Absorbed { into: s[3] });
        // The scale bound to something other than a weight: nothing folds.
        bindings[3] = SourceBinding::Cos { local: false };
        let (s, f) = fold(&src, bindings, ops(), &[], &TABLE, SPLIT);
        assert_eq!(f.role(s[3]), StepRole::Kept);
        assert_eq!(f.absorbed().count(), 0);
    }
}
