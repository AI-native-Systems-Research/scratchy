// SPDX-License-Identifier: Apache-2.0
//! THE SAMPLED ROWS OF A RESULT MATMUL, INSERTED FROM A TARGET'S DECLARED FACTS.
//!
//! The sampler reads the rows of the forward's result a step samples — each sequence's last, every
//! row of a sequence verifying drafts — so on a multi-row step the result matmul (the vocabulary
//! projection) need only compute those rows, and its output need only hold them: the construct
//! leaves their logits at the front of its output, in order (Python vLLM's `logits_indices`). A
//! target that compacts them declares for which weights ([`SampleRowsFacts`]); this pass wraps
//! each such result matmul of a multi-row canonical in one construct (one expansion, no guard):
//!
//! 1. [`SubOp::SampleRowsGather`] moves the sampled rows to the front of the activation, in place,
//!    and the matmul reads them;
//! 2. the matmul, of the sampled rows;
//! 3. [`SubOp::SampleRowsScatter`], in place over the matmul's output: what the target runs after
//!    it — the gathered activation put back, or, where the matmul ran over every row, the sampled
//!    rows' logits moved to the front;
//! 4. [`SubOp::AllRowsMatmul`], the matmul over every row taking over that output — what a step
//!    that samples every row runs instead of 1–3 (its rows are its sampled rows, in order), and
//!    never on a step 1–3 run on.
//!
//! Whether a bake point slices at all, and on which steps each part runs, is the target's
//! lowering: the tape states the dataflow, and a part that does not run leaves the buffer it would
//! rewrite in place as it was. A canonical of one row per sequence is left as it is, and so is one
//! whose caller reads every row of its result ([`ResultRows::Every`]: an encoder's hidden state); a
//! multi-row one the construct cannot wrap is refused, since its caller reads the front rows. A
//! target that samples no rows never calls this.
//!
//! The result may be the matmul's logit tail instead ([`logit_tail`]): the construct then
//! takes the matmul's place under it, and the tail reads the construct's end, as it read the
//! matmul — the sampled rows' logits, at the front.

use std::cmp::Ordering;

use crate::handoff::{Expansion, ExpansionId, LoweredDecode};
use crate::lower::{ColsDim, InputRef, LoweringInput, OpDesc, Scheme};
use crate::subtile_ir::SubOp;
use scratchy_tensors::stored::Row;

/// A target's sampled rows, as data.
pub struct SampleRowsFacts {
    /// The rows of the result matmuls whose rows the target samples.
    pub weights: &'static [Row],
}

/// The rows of a canonical's result its caller reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultRows {
    /// The rows a step samples, at the front: a decoder's logits.
    Sampled,
    /// Every row, in order: an encoder's hidden state.
    Every,
}

/// Why a canonical's sampled rows could not be inserted, naming the op at fault.
#[derive(Debug)]
pub enum SampleRowsError {
    /// The result, under its logit tail, is no matmul: nothing leaves the sampled rows at the
    /// front of it.
    NotAMatmul { op: usize, name: &'static str },
    /// The result matmul's weight is one the target samples no rows of.
    Unsampled {
        op: usize,
        name: &'static str,
        scheme: Scheme,
    },
    /// The result matmul has no activation operand.
    NoActivation { op: usize, name: &'static str },
    /// The result matmul is already part of another construct's expansion.
    AlreadyExpanded { op: usize, name: &'static str },
}

impl std::fmt::Display for SampleRowsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAMatmul { op, name } => write!(
                f,
                "op {op} ({name}): the multi-row result under its logit tail is no matmul, so \
                 nothing leaves the sampled rows at its front"
            ),
            Self::Unsampled { op, name, scheme } => write!(
                f,
                "op {op} ({name}): the target samples no rows of a result matmul stored at \
                 {scheme:?}, so \
                 nothing leaves the sampled rows at its front"
            ),
            Self::NoActivation { op, name } => write!(f, "op {op} ({name}): no activation operand"),
            Self::AlreadyExpanded { op, name } => {
                write!(f, "op {op} ({name}): already part of another expansion")
            }
        }
    }
}

/// The result's logit tail and the op under it: the chain of row-wise post-ops on the logits a
/// decoder can end on (Gemma's final soft cap, Granite's `logits_scaling`, Command-R's
/// `logit_scale`), the result's down, each the only reader of the op it reads; and the op under
/// them, the result itself when it has none.
fn logit_tail(input: &LoweringInput) -> (Vec<usize>, usize) {
    let only_reader = |j: usize| {
        (input.ops.iter().flat_map(|od| &od.inputs))
            .filter(|i| **i == InputRef::Op(j))
            .count()
            == 1
    };
    let (mut tail, mut r) = (Vec::new(), input.result);
    while let (SubOp::TanhSoftCap { .. } | SubOp::ScalarMul { .. }, [InputRef::Op(j)]) =
        (input.ops[r].op, input.ops[r].inputs.as_slice())
        && only_reader(*j)
    {
        tail.push(r);
        r = *j;
    }
    (tail, r)
}

/// The ops of the logit tail [`expand_sample_rows`] left over its construct's end, the result's
/// down: each runs over the sampled rows alone, at the front. None where it inserted no construct.
pub fn sampled_logit_tail(input: &LoweringInput) -> Vec<usize> {
    match logit_tail(input) {
        (tail, under) if matches!(input.ops[under].op, SubOp::AllRowsMatmul) => tail,
        _ => Vec::new(),
    }
}

/// Wrap `l`'s result matmul, under its logit tail, in its sampled rows, when its caller reads the
/// rows a step samples and the canonical has more than one row per sequence. Refused when it
/// cannot: a result under its logit tail that is no matmul, or a matmul whose weight `facts` do
/// not sample, would leave the rows unmoved where the caller reads the front ones.
pub fn expand_sample_rows(
    l: &LoweredDecode,
    facts: &SampleRowsFacts,
    rows: ResultRows,
) -> Result<LoweredDecode, SampleRowsError> {
    let (_, r) = logit_tail(&l.input);
    let od = &l.input.ops[r];
    if rows == ResultRows::Every || od.m.len() < 2 {
        return Ok(l.clone());
    }
    let name = od.op.name();
    let SubOp::MatmulTile { weight, .. } = od.op else {
        return Err(SampleRowsError::NotAMatmul { op: r, name });
    };
    let scheme = *weight.scheme();
    if !facts.weights.iter().any(|row| row.accepts(&scheme)) {
        return Err(SampleRowsError::Unsampled {
            op: r,
            name,
            scheme,
        });
    }
    if l.op_expansion[r].is_some() {
        return Err(SampleRowsError::AlreadyExpanded { op: r, name });
    }
    let (rows, weights) =
        (od.inputs.split_first()).ok_or(SampleRowsError::NoActivation { op: r, name })?;
    // The construct takes op `r`'s place; every reader of the result reads its end.
    let (gather, matmul, scatter, all_rows) = (r, r + 1, r + 2, r + 3);
    let at = |j: usize| match j.cmp(&r) {
        Ordering::Less => j,
        Ordering::Equal => all_rows,
        Ordering::Greater => j + 3,
    };
    let input = |i: &InputRef| match *i {
        InputRef::Op(j) => InputRef::Op(at(j)),
        ext => ext,
    };
    let desc = |op, inputs, cols| OpDesc {
        op,
        m: od.m,
        inputs,
        cols,
    };
    let weights: Vec<InputRef> = weights.iter().map(input).collect();
    let chain = |first: Vec<InputRef>| first.into_iter().chain(weights.iter().copied()).collect();
    let construct = [
        desc(SubOp::SampleRowsGather, vec![input(rows)], ColsDim::Derived),
        desc(od.op, chain(vec![InputRef::Op(gather)]), od.cols),
        desc(
            SubOp::SampleRowsScatter,
            vec![InputRef::Op(matmul)],
            ColsDim::Derived,
        ),
        desc(
            SubOp::AllRowsMatmul,
            chain(vec![InputRef::Op(gather), InputRef::Op(scatter)]),
            ColsDim::Derived,
        ),
    ];
    let mut x = l.clone();
    for od in &mut x.input.ops {
        od.inputs.iter_mut().for_each(|i| *i = input(i));
    }
    x.input.ops.splice(r..=r, construct);
    x.input.result = at(l.input.result);
    // The gather is its activation's buffer; the scatter and the all-rows matmul the matmul's.
    let rows_tile = match *rows {
        InputRef::Op(j) => l.op_tiles[j],
        InputRef::Ext(_) => None,
    };
    let tile = l.op_tiles[r];
    x.op_tiles.splice(r..=r, [rows_tile, tile, tile, tile]);
    let id = l
        .op_expansion
        .iter()
        .flatten()
        .map(|e| e.id.get() + 1)
        .max();
    let own = Some(Expansion {
        id: ExpansionId::new(id.unwrap_or(0)),
        guard: None,
    });
    x.op_expansion.splice(r..=r, [own; 4]);
    let op_of = |j: usize| if j == r { matmul } else { at(j) };
    x.norm_gain_add_tiles = (l.norm_gain_add_tiles.iter())
        .map(|(op, tile)| (op_of(*op), *tile))
        .collect();
    x.unnamed_reads = (l.unnamed_reads.iter())
        .map(|(w, r)| (op_of(*w), op_of(*r)))
        .collect();
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extent::Dims;
    use crate::handoff::SourceBinding;
    use crate::lower::test_schemes::{U4_G64_ROW, uint_grouped};
    use crate::lower::{GemmWeight, LoweringInput};
    use crate::subtile_ir::{GainConvention, SourceShape, ValidatedGraph, lower_region};
    use crate::subtile_tape::lower_dag_to_tape;
    use crate::tape_colouring::{ColourFacts, ColourRule, FoldFacts, OutputAlias, colour_tape};
    use crate::tape_steps::OperandIx;
    use InputRef::{Ext, Op};

    const U4_G64: SampleRowsFacts = SampleRowsFacts {
        weights: &[U4_G64_ROW],
    };

    fn u4_g64(k: u32) -> GemmWeight {
        GemmWeight::mint(uint_grouped(4, 64), 512, k).expect("a 4-bit g64 weight")
    }

    /// A final norm and the result projection onto a 512-wide vocabulary, `m` rows each: op `i`
    /// realizes tile `i`.
    fn head(m: u32, weight: GemmWeight) -> LoweredDecode {
        let desc = |op, inputs| OpDesc::literal(op, m, inputs);
        let norm = SubOp::RmsNorm {
            eps: 1e-5,
            gain: GainConvention::Scale,
        };
        let input = LoweringInput {
            dims: Dims::default(),
            exported: None,
            sources: vec![
                SourceShape::lit(1, 256),
                SourceShape::lit(1, 256),
                SourceShape::lit(256, 512),
            ],
            ops: vec![
                desc(norm, vec![Ext(0), Ext(1)]),
                desc(SubOp::MatmulTile { n: 512, weight }, vec![Op(0), Ext(2)]),
            ],
            result: 1,
        };
        LoweredDecode::new(
            input,
            vec![
                SourceBinding::EmbeddedHidden,
                SourceBinding::Weight { id: 0, index: None },
                SourceBinding::Weight { id: 1, index: None },
            ],
            vec![Some((0, 0)), Some((1, 0))],
            Default::default(),
            vec![None; 2],
            Vec::new(),
        )
        .expect("one embed row")
    }

    fn names(l: &LoweredDecode) -> Vec<&'static str> {
        l.input.ops.iter().map(|od| od.op.name()).collect()
    }

    /// A multi-row result matmul: the gather over its activation, which it reads; the scatter
    /// over its output; the all-rows matmul over the gathered rows and the scattered output, with
    /// the matmul's weight — the new result. One construct, unguarded; the gather is its
    /// activation's tile, the rest the matmul's.
    #[test]
    fn a_multi_row_result_matmul_is_sampled() {
        let x = expand_sample_rows(&head(2, u4_g64(256)), &U4_G64, ResultRows::Sampled)
            .expect("expands");
        assert_eq!(
            names(&x),
            [
                "RmsNorm",
                "SampleRowsGather",
                "MatmulTile",
                "SampleRowsScatter",
                "AllRowsMatmul"
            ]
        );
        let ins = |i: usize| x.input.ops[i].inputs.clone();
        assert_eq!(ins(1), [Op(0)]);
        assert_eq!(ins(2), [Op(1), Ext(2)]);
        assert_eq!(ins(3), [Op(2)]);
        assert_eq!(ins(4), [Op(1), Op(3), Ext(2)]);
        assert_eq!(x.input.result, 4);
        let (t0, t1) = (Some((0, 0)), Some((1, 0)));
        assert_eq!(x.op_tiles, [t0, t0, t1, t1, t1]);
        let id = x.op_expansion[1].map(|e| e.id);
        assert!(id.is_some() && x.op_expansion[1..].iter().all(|e| e.map(|e| e.id) == id));
        assert!(
            x.op_expansion[1..]
                .iter()
                .all(|e| e.is_some_and(|e| e.guard.is_none()))
        );
        assert_eq!(x.op_expansion[0], None);
        assert!(x.input.ops.iter().all(|od| od.m.len() == 2));
    }

    /// One row per sequence, or a result whose caller reads every row: the op list comes back as
    /// it was, whatever the result is.
    #[test]
    fn a_one_row_or_whole_result_is_left_as_it_is() {
        let unchanged = |l: LoweredDecode, rows| {
            let x = expand_sample_rows(&l, &U4_G64, rows).expect("passes through");
            assert_eq!(names(&x), names(&l));
            assert_eq!(x.input.result, l.input.result);
        };
        let cap = SubOp::TanhSoftCap { cap: 30.0 };
        for rows in [ResultRows::Sampled, ResultRows::Every] {
            unchanged(head(1, u4_g64(256)), rows);
            unchanged(head(1, GemmWeight::DENSE), rows);
            unchanged(then(head(1, u4_g64(256)), cap, 1), rows);
        }
        unchanged(head(2, u4_g64(256)), ResultRows::Every);
        unchanged(head(2, GemmWeight::DENSE), ResultRows::Every);
        unchanged(then(head(2, u4_g64(256)), cap, 0), ResultRows::Every);
    }

    /// A multi-row result its caller samples, which the construct cannot wrap — a weight the
    /// target does not sample, a result under its logit tail that is no matmul — is refused,
    /// naming the op: the caller would read the front rows of a result that never moved them.
    #[test]
    fn an_unwrappable_sampled_result_is_refused() {
        let refused = |l: LoweredDecode| match expand_sample_rows(&l, &U4_G64, ResultRows::Sampled)
        {
            Ok(_) => panic!("expected a refusal"),
            Err(e) => e,
        };
        match refused(head(2, GemmWeight::DENSE)) {
            SampleRowsError::Unsampled {
                op: 1,
                name: "MatmulTile",
                scheme: Scheme::DENSE,
            } => {}
            other => panic!("expected Unsampled at op 1, got {other:?}"),
        }
        // A cap over the norm, and a scale beside another reader of the matmul: neither is the
        // matmul's tail, so the result under it is the post-op itself.
        let cap = SubOp::TanhSoftCap { cap: 30.0 };
        match refused(then(head(2, u4_g64(256)), cap, 0)) {
            SampleRowsError::NotAMatmul {
                op: 2,
                name: "TanhSoftCap",
            } => {}
            other => panic!("expected NotAMatmul at op 2, got {other:?}"),
        }
        let scale = SubOp::ScalarMul { scale: 0.25 };
        match refused(then(then(head(2, u4_g64(256)), cap, 1), scale, 1)) {
            SampleRowsError::NotAMatmul {
                op: 3,
                name: "ScalarMul",
            } => {}
            other => panic!("expected NotAMatmul at op 3, got {other:?}"),
        }
    }

    /// `l` with `op` over op `of`'s output appended as its result, on a tile of its own.
    fn then(mut l: LoweredDecode, op: crate::lower::ArchOp, of: usize) -> LoweredDecode {
        let m = l.input.ops[of].m.len();
        l.input.ops.push(OpDesc::literal(op, m, vec![Op(of)]));
        l.input.result = l.input.ops.len() - 1;
        l.op_tiles.push(Some((l.input.ops.len() as u32 - 1, 0)));
        l.op_expansion.push(None);
        l
    }

    /// A result matmul under its logit tail (a soft cap, then a scale) is sampled as a result
    /// matmul is: the construct takes the matmul's place, the tail reads its end and stays the
    /// result, on its own tiles and outside the construct.
    #[test]
    fn a_result_matmul_under_its_logit_tail_is_sampled() {
        let capped = then(head(2, u4_g64(256)), SubOp::TanhSoftCap { cap: 30.0 }, 1);
        let tailed = then(capped, SubOp::ScalarMul { scale: 0.25 }, 2);
        let x = expand_sample_rows(&tailed, &U4_G64, ResultRows::Sampled).expect("expands");
        assert_eq!(
            names(&x),
            [
                "RmsNorm",
                "SampleRowsGather",
                "MatmulTile",
                "SampleRowsScatter",
                "AllRowsMatmul",
                "TanhSoftCap",
                "ScalarMul"
            ]
        );
        let ins = |i: usize| x.input.ops[i].inputs.clone();
        assert_eq!(ins(4), [Op(1), Op(3), Ext(2)]);
        assert_eq!((ins(5), ins(6)), (vec![Op(4)], vec![Op(5)]));
        assert_eq!(x.input.result, 6);
        let (t0, t1) = (Some((0, 0)), Some((1, 0)));
        assert_eq!(x.op_tiles, [t0, t0, t1, t1, t1, Some((2, 0)), Some((3, 0))]);
        assert!(x.op_expansion[1..5].iter().all(Option::is_some));
        assert_eq!(x.op_expansion[5..], [None, None]);
        // The tail over the construct runs over the sampled rows; the same tail over the plain
        // matmul it replaced, over every row.
        assert_eq!(sampled_logit_tail(&x.input), [6, 5]);
        assert_eq!(sampled_logit_tail(&tailed.input), [] as [usize; 0]);
    }

    /// A result matmul some construct already expanded to is refused, by name.
    #[test]
    fn an_expanded_result_matmul_is_refused() {
        let mut l = head(2, u4_g64(256));
        l.op_expansion[1] = Some(Expansion {
            id: ExpansionId::new(0),
            guard: None,
        });
        match expand_sample_rows(&l, &U4_G64, ResultRows::Sampled) {
            Err(SampleRowsError::AlreadyExpanded { op: 1, name }) => assert_eq!(name, "MatmulTile"),
            other => panic!("expected AlreadyExpanded at op 1, got {other:?}"),
        }
    }

    /// The construct takes the next expansion id after every existing one.
    #[test]
    fn the_construct_takes_a_fresh_expansion_id() {
        let mut l = head(2, u4_g64(256));
        l.op_expansion[0] = Some(Expansion {
            id: ExpansionId::new(6),
            guard: None,
        });
        let x = expand_sample_rows(&l, &U4_G64, ResultRows::Sampled).expect("expands");
        assert_eq!(x.op_expansion[2].map(|e| e.id), Some(ExpansionId::new(7)));
    }

    /// Under a target's in-place facts for the construct, the sampled canonical colours as the
    /// plain one does, under a logit tail or not: every inserted step aliases a buffer the plain
    /// tape already holds, so the colour count and the result's colour are the plain tape's.
    #[test]
    fn the_construct_colours_as_the_plain_matmul() {
        fn rule(op: &SubOp) -> ColourRule {
            let fresh = ColourRule::FRESH;
            let over = |k| fresh.output(OutputAlias::Operand(OperandIx::new(k)));
            match op {
                SubOp::SampleRowsGather | SubOp::SampleRowsScatter => over(0),
                SubOp::AllRowsMatmul => over(1),
                SubOp::MatmulTile { .. } => fresh.reads_across(),
                _ => fresh,
            }
        }
        let facts = ColourFacts {
            rule,
            colour_zero: SourceBinding::EmbeddedHidden,
        };
        let colours = |l: &LoweredDecode| {
            let graph = lower_region(&l.input, std::num::NonZeroU32::MAX);
            let tape = lower_dag_to_tape(&ValidatedGraph::new(&graph).expect("a valid graph"));
            let c = colour_tape(&graph, &tape, l.bindings(), &FoldFacts::default(), &facts)
                .expect("colours");
            (c.count(), c.result())
        };
        let capped = then(head(2, u4_g64(256)), SubOp::TanhSoftCap { cap: 30.0 }, 1);
        for plain in [head(2, u4_g64(256)), capped] {
            let sampled =
                expand_sample_rows(&plain, &U4_G64, ResultRows::Sampled).expect("expands");
            assert_eq!(colours(&sampled), colours(&plain));
        }
    }
}
