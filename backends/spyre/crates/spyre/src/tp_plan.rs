// SPDX-License-Identifier: Apache-2.0
//! Spyre's half of tensor parallelism: the target facts the shared analysis takes as INPUT, and the
//! bake-time collective facts derived from its OUTPUT.
//!
//! The analysis (`scratchy_subtile::tensor_parallel`) is target-neutral and decides where every
//! collective goes. Spyre contributes two facts to it — the column granule it can split at
//! ([`SPYRE_SPLIT_GRANULE`], one fp16 stick), and how a forward's partials settle
//! ([`SPYRE_DECODE_SETTLE`] at decode, [`SPYRE_PREFILL_SETTLE`] at prefill) — and reads back the
//! sharded forward: each collective
//! becomes consume launches over stick-column fragments of its operand ([`consume_fragments`]), each
//! operand minted once ([`collective_operand`]), and each sender's block of the receive window is
//! as wide as the widest of them ([`RecvWindow::block_for`]). Nothing here decides a placement.
//!
//! ⭐ THE WORLD IS THE TYPE `T` — one world, named once by the build's `tp/N`, for the analysis that
//! sharded the forward and for every bundle that runs it. Nothing here reads a world back.

use ktir_superdsc::superdsc_opspec::{DataFormat, Fp16};
use scratchy_subtile::lower::LoweringInput;
use scratchy_subtile::tensor_parallel::{
    self, PartialSettle, ShardRefusal, ShardedForward, SplitGranule,
};

use crate::bundle_code::collective::{
    CollectiveOperand, CollectiveRows, Fragment, FragmentRefusal, RecvWindow, Tp, fragments,
};
use scratchy_subtile::subtile_ir::{RopeForm, SubtileIR, SubtileNode};

/// The narrowest column block spyre splits a tensor at: one fp16 stick. A per-rank extent that is
/// not whole sticks is not a layout the device's tiles can address, so the analysis replicates such
/// an op instead of splitting it.
pub const SPYRE_SPLIT_GRANULE: SplitGranule =
    SplitGranule::of::<{ <Fp16 as DataFormat>::ELEMS_PER_STICK }>();

/// ⭐ A SPYRE DECODE FORWARD SETTLES BY ALL-REDUCE; A PREFILL CHUNK BY SCATTER AND GATHER. Every
/// message is its own send CB (`RunPlace::ALONE`), and an every-peer exchange sends W − 1 per
/// collective: at W = 4 a site's transport is 8 CBs against the all-reduce's 4, and its consume
/// 8 programs against 2. A decode forward's partial is its requests' rows, a few KB, where those
/// fixed costs are the whole cost (granite-3.1-8b tp/4 r1: +0.36 ms a token, #1429 7338544354).
/// A prefill chunk's is its tokens' rows, where the bytes the scatter saves win (−146 µs a layer
/// per chunk, same run).
pub const SPYRE_DECODE_SETTLE: PartialSettle = PartialSettle::AllReduce;
pub const SPYRE_PREFILL_SETTLE: PartialSettle = PartialSettle::ScatterGather;

/// ⭐ THE ONE MINT OF A COLLECTIVE'S OPERAND — its kind of rows and its columns. A collective on
/// the result projection's chain to the draw ([`scratchy_triton_splice::lm_head_tail`]: a split
/// vocabulary's all-gather) carries ANSWER rows — the rung's requests at decode, the sampled rows
/// a prefill chunk's folded tail computes; every other collective carries TOKEN rows. The window
/// layout and every consume's cut read this, so the two cannot disagree on a block.
pub fn collective_operand<F: RopeForm>(
    node: &SubtileNode<F>,
    ir: &SubtileIR<F>,
) -> CollectiveOperand {
    let rows = if scratchy_triton_splice::lm_head_tail(ir).is_some_and(|t| t.contains(&node.id)) {
        CollectiveRows::Answers
    } else {
        CollectiveRows::Tokens
    };
    CollectiveOperand::new(rows, node.inputs[0].region.cols.len())
}

/// ⭐ THE ONE CUT OF A COLLECTIVE'S OPERAND — the consume launches the emitter mints for `rows` rows
/// of `operand`, cut at the operand's own block, which the window's block is at least as wide as
/// ([`RecvWindow::block_for`]), so no fragment can be wider than the window it lands in.
///
/// ⛔ CUT AT ONE BLOCK (`CollectiveOperand::block_bytes` — the most rows of its kind), never at
/// the wire: a send moves any payload as its run of messages (`Payload::messages`), but two
/// fragments of one collective cannot share its cut — the peer's next fragment can land while
/// this rank still consumes the last (a wdone says "landed", never "read"). Every operand a bundle
/// hands a collective has at most its kind's rows, so the cut is always ONE fragment.
pub fn consume_fragments<T: Tp>(
    operand: CollectiveOperand,
    rows: u32,
) -> Result<Vec<Fragment>, FragmentRefusal> {
    match RecvWindow::<T>::block_bytes_for(operand) {
        Some(block) => fragments(rows, operand.cols(), block),
        None if operand.cols() == 0 => Err(FragmentRefusal::RaggedCols { cols: 0 }),
        None => Err(FragmentRefusal::BlockPastWindow { operand }),
    }
}

/// A forward sharded for world `T`.
#[derive(Clone, Debug)]
pub struct TpBake<T: Tp> {
    pub sharded: ShardedForward<T>,
}

/// Shard `input` for world `T` at spyre's split granule, settling partials as `settle` states.
pub fn tp_bake<T: Tp>(
    input: &LoweringInput,
    settle: PartialSettle,
) -> Result<TpBake<T>, ShardRefusal> {
    let () = T::CHECKED;
    tensor_parallel::shard::<T>(input, SPYRE_SPLIT_GRANULE, settle, &[])
        .map(|sharded| TpBake { sharded })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle_code::collective::{Rank, TpWorld, ranks};
    use scratchy_subtile::fixtures::one_layer_input;

    /// Run `check` at every world width spyre's tests cover: no law here may hold at one width
    /// only.
    macro_rules! at_every_world {
        ($check:ident) => {
            $check::<TpWorld<2>>();
            $check::<TpWorld<4>>();
            $check::<TpWorld<8>>();
        };
    }

    /// The extent pair every `lower_graph_*` call below states for its graph: these fixtures are
    /// ONE request of ONE row (m=1, no AttnDecode), proven against `ir` by the bake's own mint
    /// ([`scratchy_triton_splice::GraphExtent::of`]).
    fn one_row_one_request<F: scratchy_subtile::subtile_ir::RopeForm>(
        ir: &scratchy_subtile::subtile_ir::SubtileIR<F>,
    ) -> scratchy_triton_splice::GraphExtent {
        let pair = ktir_superdsc::sdsc_abstract::QueryExtent::of_baked_rung(
            ktir_superdsc::sdsc_abstract::RungWidth::of_baked_rows(1)
                .expect("the fixtures' row count is nonzero"),
            ktir_superdsc::sdsc_abstract::RungCap::ONE,
        )
        .expect("one row at one request fits a u32");
        scratchy_triton_splice::GraphExtent::of(ir, pair, false)
            .unwrap_or_else(|e| panic!("one row, one request describes the fixture: {e}"))
    }

    /// One rank: no collective, no window — the tp=1 identity at the plan's level.
    #[test]
    fn one_rank_needs_no_window() {
        let b = tp_bake::<TpWorld<1>>(&one_layer_input(), SPYRE_DECODE_SETTLE).unwrap();
        assert!(b.sharded.collectives.is_empty());
    }

    /// Any world on the decode layer, under BOTH settles: each collective carries TOKEN rows —
    /// the layer's two partials weave two all-reduces at the decode settle, a reduce-scatter and
    /// its gather each at the prefill settle, the scatter's operand the full-width partial the
    /// all-reduce carried — and the window's block holds `WINDOW_ROWS` rows of the WIDEST of them
    /// (the all-reduce's operand, unchanged by the settle; the gathers after scatters are
    /// narrower), so the decode bundle and every prefill rung place the same window.
    #[test]
    fn a_world_sizes_its_window_blocks_to_the_widest_chunk_of_hidden_rows() {
        use crate::bundle_code::collective::WINDOW_ROWS;
        use scratchy_subtile::subtile_ir::{SubOp, lower_region};
        fn check<T: Tp>() {
            for (settle, sites) in [
                (SPYRE_DECODE_SETTLE, 2usize),
                (SPYRE_PREFILL_SETTLE, 4usize),
            ] {
                let b = tp_bake::<T>(&one_layer_input(), settle).unwrap();
                assert_eq!(
                    b.sharded.collectives.len(),
                    sites,
                    "world {}: two partials, {:?} weaving {sites} collectives",
                    T::RANKS,
                    settle
                );
                let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(1).unwrap());
                let operands: Vec<CollectiveOperand> = (ir.nodes.iter())
                    .filter(|n| {
                        matches!(
                            n.op,
                            SubOp::AllReduce
                                | SubOp::AllGather { .. }
                                | SubOp::ReduceScatter { .. }
                        )
                    })
                    .map(|n| collective_operand(n, &ir))
                    .collect();
                assert_eq!(operands.len(), sites);
                assert!(operands.iter().all(|o| o.rows() == CollectiveRows::Tokens));
                let hidden_bytes = 2048 * u64::from(<Fp16 as DataFormat>::WORD_LENGTH);
                assert_eq!(
                    RecvWindow::<T>::block_for(operands.iter().copied())
                        .unwrap()
                        .unwrap()
                        .get(),
                    hidden_bytes * u64::from(WINDOW_ROWS)
                );
                assert_eq!(consume_fragments::<T>(operands[0], 1).unwrap().len(), 1);
                assert_eq!(
                    consume_fragments::<T>(operands[0], WINDOW_ROWS)
                        .unwrap()
                        .len(),
                    1
                );
            }
        }
        at_every_world!(check);
    }

    /// ⭐ A SPLIT VOCABULARY'S GATHER CARRIES ANSWER ROWS: the result projection's all-gather is
    /// minted `Answers`, so its block is `ANSWER_ROWS` rows of a rank's vocabulary columns — a
    /// 262,144-wide vocabulary's gather fits one block at tp4 and tp8, where `WINDOW_ROWS` token
    /// rows of it would pass every world's sid budget.
    #[test]
    fn a_split_vocabulary_gather_is_sized_by_its_answer_rows() {
        use crate::bundle_code::collective::ANSWER_ROWS;
        use scratchy_subtile::fixtures::vocab_projection;
        use scratchy_subtile::subtile_ir::{SubOp, lower_region};
        fn check<T: Tp>() {
            let v = 262_144u32;
            let b = tp_bake::<T>(&vocab_projection(2048, v), SPYRE_PREFILL_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(1).unwrap());
            let gather = (ir.nodes.iter())
                .find(|n| matches!(n.op, SubOp::AllGather { .. }))
                .unwrap();
            let operand = collective_operand(gather, &ir);
            assert_eq!(operand.rows(), CollectiveRows::Answers);
            assert_eq!(operand.cols(), v / T::RANKS);
            let block = RecvWindow::<T>::block_for([operand]).unwrap().unwrap();
            assert_eq!(
                block.get(),
                u64::from(v / T::RANKS)
                    * u64::from(<Fp16 as DataFormat>::WORD_LENGTH)
                    * u64::from(ANSWER_ROWS)
            );
            assert_eq!(
                consume_fragments::<T>(operand, ANSWER_ROWS).unwrap().len(),
                1
            );
            let as_tokens = CollectiveOperand::new(CollectiveRows::Tokens, operand.cols());
            assert!(RecvWindow::<T>::block_bytes_for(as_tokens).is_none());
            assert_eq!(
                consume_fragments::<T>(as_tokens, 1),
                Err(FragmentRefusal::BlockPastWindow { operand: as_tokens })
            );
        }
        check::<TpWorld<4>>();
        check::<TpWorld<8>>();
    }

    /// ⭐ THE EMISSION, END TO END ON THE HOST, AT EVERY WORLD: an MLP sublayer whose hidden width
    /// does NOT split (2112 columns: a whole number of sticks, never a multiple of `W` sticks),
    /// lowered to SubtileIR, through the producer's own node lowering and the launch index. Its
    /// all-reduce stays an all-reduce, and becomes, PER RANK, `log2(W)` device programs —
    /// spyre-comms' pairwise rounds, one add each — each carrying its round's consume marker that
    /// plays at that rank. Round 0 sends and adds the partial; every later round the output the
    /// round before wrote. Its sends are no program at all: F-send control blocks the CB pipeline
    /// issues from what the consume names. Each (rank, round) consume is its own launch group.
    /// (A width that splits lowers to the reduce-scatter and its gather — the test below.)
    #[test]
    fn an_all_reduce_lowers_to_one_consume_group_per_rank_and_round_naming_its_sends() {
        use crate::lower_subtile_tape_to_ktir::{NodeLowering, WeightFolds, lower_one_node};
        use crate::lower_subtile_tape_to_superdsc::{FoldGrouping, launch_index};
        use ktir_superdsc::collective::{CollectiveKind, Exchange, WindowCut, pairwise_rounds};
        use ktir_superdsc::ktir_node::ActiveCap;
        use ktir_superdsc::place::PlaceId;
        use scratchy_subtile::fixtures::mlp_sublayer;
        use scratchy_subtile::subtile_ir::{SubOp, lower_region};

        fn check<T: Tp>() {
            let n = T::RANKS as usize;
            let rounds = T::PAIRWISE_ROUNDS as usize;
            let b = tp_bake::<T>(&mlp_sublayer(2112, 8192), SPYRE_DECODE_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let mut ops = Vec::new();
            let mut nodes = Vec::new();
            let folds = WeightFolds::of(&ir);
            for node in ir.nodes.iter().filter(|n| matches!(n.op, SubOp::AllReduce)) {
                nodes.push(node);
                match lower_one_node::<T, _>(
                    node,
                    &ir,
                    &folds,
                    ActiveCap::FULL,
                    false,
                    one_row_one_request(&ir),
                ) {
                    NodeLowering::Ops(v) => ops.extend(v),
                    NodeLowering::Unhandled(why) => panic!("the collective did not lower: {why}"),
                    NodeLowering::HostRouted(k) => panic!("the collective was host-routed: {k}"),
                }
            }
            assert_eq!(
                ops.len(),
                nodes.len() * n * rounds,
                "world {n}: per all-reduce, per rank, log2(W) adds — and no send program"
            );
            // The un-rolled graph's collectives and their cuts, in node order.
            let collectives: Vec<_> = ir
                .nodes
                .iter()
                .filter(|n| crate::lower_subtile_tape_to_superdsc::is_collective(&n.op))
                .map(|n| n.id)
                .collect();
            let forward = ktir_superdsc::collective::ForwardCuts::unrolled(collectives.len());
            let seats: &[WindowCut] = forward.units().next().unwrap();
            for (i, e) in ops.iter().enumerate() {
                let c = e.tp_consume.expect("every program is a consume");
                let k = i / (n * rounds);
                let round = pairwise_rounds::<T>().nth(i % rounds).unwrap();
                let sent = if round.get() == 0 {
                    nodes[k].inputs[0].tensor
                } else {
                    nodes[k].output.tensor
                };
                assert_eq!(
                    (c.operand, c.exchange),
                    (PlaceId::Act(sent.index() as u32), Exchange::Pairwise(round)),
                    "round 0 sends the partial, later rounds the running sum"
                );
                assert_eq!(c.exchange.kind(), CollectiveKind::AllReduce);
                assert_eq!(
                    c.cut,
                    seats[collectives
                        .iter()
                        .position(|id| *id == nodes[k].id)
                        .unwrap()],
                    "each collective at its seat in the un-rolled graph"
                );
                assert_eq!(
                    c.fragment,
                    consume_fragments::<T>(CollectiveOperand::new(CollectiveRows::Tokens, 2112), 1)
                        .unwrap()[0],
                    "the whole partial"
                );
                assert_eq!(
                    c.plays_at.get() as usize,
                    (i % (n * rounds)) / rounds,
                    "each rank's rounds play at that rank"
                );
                // Each round's add reads its partner's block of the cut, and no other.
                let read: std::collections::BTreeSet<u32> = e
                    .ktir
                    .as_ref()
                    .expect("a program")
                    .bindings
                    .iter()
                    .map(|b| b.get())
                    .collect();
                let partner = c.plays_at.partner(round);
                for s in ranks::<T>() {
                    assert_eq!(
                        read.contains(&c.cut.block_tid(s)),
                        s == partner,
                        "world {n}: rank {} round {} reads rank {}'s block iff it is the partner",
                        c.plays_at.get(),
                        round.get(),
                        s.get()
                    );
                }
            }
            let shifts = launch_index(&ops, FoldGrouping::Split);
            assert_eq!(
                shifts.len(),
                nodes.len() * n * rounds,
                "one launch group per (collective, rank, round)"
            );
        }
        at_every_world!(check);
    }

    /// ⭐ THE REDUCE-SCATTER'S EMISSION, END TO END ON THE HOST, AT EVERY WORLD: the splitting
    /// width's all-reduce is a reduce-scatter and the gather after it. PER RANK, the scatter's
    /// consume group is ONE block copy — the operand's own column block `me` into the output, the
    /// `q_me` leg the pair holding `me` reads — then `W − 1` binary `Add`s, the pairwise tree level
    /// by level, each non-final sum into a window block of its pair, the final one writing the
    /// output; every program carries the rank's ONE consume. The gather after it is `W` block
    /// copies per rank, a consume of its own at ANOTHER cut (the scatter is the graph's first
    /// collective, the gather its last). The sends are no program at all: F-send control blocks the CB pipeline
    /// issues from what the consume names.
    #[test]
    fn a_reduce_scatter_lowers_to_one_copy_and_w_minus_1_adds_per_rank() {
        use crate::lower_subtile_tape_to_ktir::{NodeLowering, WeightFolds, lower_one_node};
        use crate::lower_subtile_tape_to_superdsc::{FoldGrouping, launch_index};
        use ktir_superdsc::collective::{CollectiveKind, Exchange, WindowCut};
        use ktir_superdsc::ktir_node::ActiveCap;
        use ktir_superdsc::place::PlaceId;
        use scratchy_subtile::fixtures::mlp_sublayer;
        use scratchy_subtile::subtile_ir::{SubOp, lower_region};

        fn check<T: Tp>() {
            let n = T::RANKS as usize;
            let b = tp_bake::<T>(&mlp_sublayer(2048, 8192), SPYRE_PREFILL_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let folds = WeightFolds::of(&ir);
            let mut ops = Vec::new();
            let mut scatter = None;
            let mut gather = None;
            for node in ir
                .nodes
                .iter()
                .filter(|n| matches!(n.op, SubOp::ReduceScatter { .. } | SubOp::AllGather { .. }))
            {
                match node.op {
                    SubOp::ReduceScatter { .. } => scatter = Some(node),
                    _ => gather = Some(node),
                }
                match lower_one_node::<T, _>(
                    node,
                    &ir,
                    &folds,
                    ActiveCap::FULL,
                    false,
                    one_row_one_request(&ir),
                ) {
                    NodeLowering::Ops(v) => ops.extend(v),
                    NodeLowering::Unhandled(why) => panic!("the collective did not lower: {why}"),
                    NodeLowering::HostRouted(k) => panic!("the collective was host-routed: {k}"),
                }
            }
            let (scatter, gather) = (scatter.expect("a scatter"), gather.expect("its gather"));
            let partial = scatter.inputs[0].tensor.index() as u32;
            let scattered = scatter.output.tensor.index() as u32;
            let whole = gather.output.tensor.index() as u32;
            assert_eq!(
                scatter.output.tensor, gather.inputs[0].tensor,
                "the gather restores what the scatter left"
            );
            let fragment = |cols: u32| {
                consume_fragments::<T>(CollectiveOperand::new(CollectiveRows::Tokens, cols), 1)
                    .unwrap()[0]
            };
            let cut = WindowCut::ALL[0];
            let next_cut = WindowCut::ALL[1];
            let block = |r: u32| cut.block_tid(ktir_superdsc::collective::Rank::<T>::baked(r));
            // ⭐ PER RANK: the scatter's copy and tree, then the gather's copies — names, consumes,
            // and exactly the bindings each program's operands state.
            for me in ranks::<T>() {
                let mine: Vec<_> = ops
                    .iter()
                    .filter(|e| {
                        e.tp_consume.is_some_and(|c| {
                            c.exchange.kind() == CollectiveKind::ReduceScatter && c.plays_at == me
                        })
                    })
                    .collect();
                assert_eq!(
                    mine.len(),
                    1 + (n - 1),
                    "world {n}: rank {}'s scatter is one copy and W−1 adds",
                    me.get()
                );
                for e in &mine {
                    let c = e.tp_consume.unwrap();
                    assert_eq!(
                        (c.exchange.kind(), c.operand, c.exchange, c.cut),
                        (
                            CollectiveKind::ReduceScatter,
                            PlaceId::Act(partial),
                            Exchange::Scatter {
                                block: fragment(2048 / T::RANKS)
                            },
                            cut
                        ),
                        "rank {}'s one scatter consume names the partial, at cut 0",
                        me.get()
                    );
                    assert_eq!(
                        c.fragment,
                        fragment(2048),
                        "the whole partial — the sends slice their peer's block out of it"
                    );
                }
                // The copy: `q_me`, the operand's block `me`, into the output.
                assert_eq!(
                    mine[0].op_name,
                    format!("tpscatter_s{}_r{}_q", scatter.id.index(), me.get())
                );
                assert_eq!(
                    set_of(mine[0]),
                    std::collections::BTreeSet::from([partial, scattered]),
                    "the copy reads the operand and writes the output"
                );
                // The tree's programs, level by level: level `l` pairs the level before's items
                // — `W / 2^(l+1)` adds, the last level's one writing the output — each named
                // for its level and its pair.
                let mut at = 1usize;
                for level in 0..n.trailing_zeros() {
                    for i in 0..(n >> (level + 1)) {
                        assert_eq!(
                            mine[at].op_name,
                            format!(
                                "tpscatter_s{}_r{}_l{}_{}",
                                scatter.id.index(),
                                me.get(),
                                level,
                                i
                            )
                        );
                        at += 1;
                    }
                }
                assert_eq!(at, mine.len(), "the tree's programs, level by level");
                // ⭐ THE PAIRING, STATED LITERALLY AT W = 4 — not recomputed from the law the
                // lowering runs: level 0 pairs the partials `(q0, q1)` and `(q2, q3)`, level 1
                // the two sums, the final writing the output. `q_me` is the output (the copy
                // wrote it); every other `q_s` is rank `s`'s landing; a pair's sum lands in the
                // block of the pair's member that is not `me`'s own leg — the other member's for
                // `me`'s own pair, the first's for every other.
                if T::RANKS == 4 {
                    let (o, w) = (scattered, block);
                    let literal: [([u32; 2], u32); 3] = match me.get() {
                        0 => [([o, w(1)], w(1)), ([w(2), w(3)], w(2)), ([w(1), w(2)], o)],
                        1 => [([w(0), o], w(0)), ([w(2), w(3)], w(2)), ([w(0), w(2)], o)],
                        2 => [([w(0), w(1)], w(0)), ([o, w(3)], w(3)), ([w(0), w(3)], o)],
                        _ => [([w(0), w(1)], w(0)), ([w(2), o], w(2)), ([w(0), w(2)], o)],
                    };
                    for (row, e) in literal.iter().zip(&mine[1..]) {
                        let (reads, write) = row;
                        let mut want: std::collections::BTreeSet<u32> =
                            reads.iter().copied().collect();
                        want.insert(*write);
                        assert_eq!(
                            set_of(e),
                            want,
                            "rank {}'s literal tree: reads {reads:?}, writes {write}",
                            me.get()
                        );
                    }
                }
                // `me`'s own block: nothing lands in it and nothing reads it — `q_me` comes from
                // the operand, and no pair's target is `me`'s own leg.
                for e in &mine {
                    assert!(
                        !set_of(e).contains(&block(me.get())),
                        "rank {}'s own block is never addressed",
                        me.get()
                    );
                }
                // The gather: `W` copies per rank, the next cut, every rank's block to its
                // columns.
                let gathered: Vec<_> = ops
                    .iter()
                    .filter(|e| {
                        e.tp_consume.is_some_and(|c| {
                            c.exchange.kind() == CollectiveKind::AllGather && c.plays_at == me
                        })
                    })
                    .collect();
                assert_eq!(gathered.len(), n, "world {n}: the gather's W copies");
                for (s, e) in gathered.iter().enumerate() {
                    let c = e.tp_consume.unwrap();
                    assert_eq!(
                        (c.exchange.kind(), c.operand, c.cut),
                        (CollectiveKind::AllGather, PlaceId::Act(scattered), next_cut),
                        "the gather reads the scatter's output at the next cut"
                    );
                    assert_eq!(c.fragment, fragment(2048 / T::RANKS));
                    assert_eq!(
                        e.op_name,
                        format!("tpgather_s{}_r{}_b{}", gather.id.index(), me.get(), s)
                    );
                    let src = if s == me.get() as usize {
                        scattered
                    } else {
                        // The gather's peers land in ITS cut — the next one.
                        next_cut.block_tid(ktir_superdsc::collective::Rank::<T>::baked(s as u32))
                    };
                    assert_eq!(
                        set_of(e),
                        [src, whole]
                            .into_iter()
                            .collect::<std::collections::BTreeSet<_>>()
                    );
                }
            }
            let shifts = launch_index(&ops, FoldGrouping::Split);
            assert_eq!(
                shifts.len(),
                2 * n,
                "one launch group per (collective, rank)"
            );
        }

        /// The tids one program binds.
        fn set_of<T: Tp>(e: &ktir_superdsc::emit::EmittedOp<T>) -> std::collections::BTreeSet<u32> {
            e.ktir
                .as_ref()
                .expect("a program")
                .bindings
                .iter()
                .map(|b| b.get())
                .collect()
        }

        at_every_world!(check);
    }

    /// ⭐ THROUGH THE DOOR, AS A BAKE LOWERS IT: the consume marker survives the SuperDSC door, and
    /// the launch index makes ONE group per (collective, rank) whose shifts carry the marker — the
    /// splitting width's reduce-scatter (one consume per rank, its one scatter exchange) and the
    /// gather after it (one per rank, its one every-peer exchange), each at its own cut.
    #[test]
    fn the_consume_survives_the_door_as_one_group_per_rank() {
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_superdsc;
        use crate::lower_subtile_tape_to_superdsc::{FoldGrouping, launch_index};
        use ktir_superdsc::collective::CollectiveKind;
        use ktir_superdsc::ktir_node::ActiveCap;
        use scratchy_subtile::fixtures::mlp_sublayer;
        use scratchy_subtile::subtile_ir::lower_region;
        use scratchy_subtile::tensor_parallel::CollectiveKind as Shared;

        fn check<T: Tp>() {
            let b = tp_bake::<T>(&mlp_sublayer(2048, 8192), SPYRE_PREFILL_SETTLE).unwrap();
            let kinds: Vec<Shared> = b.sharded.collectives.iter().map(|c| c.kind).collect();
            assert_eq!(
                kinds,
                vec![Shared::ReduceScatter, Shared::AllGather],
                "the splitting width's all-reduce is a reduce-scatter and its gather"
            );
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = [2u32, 3, 4].into_iter().collect();
            let (ops, _layout) = lower_graph_to_superdsc::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_row_one_request(&ir),
                crate::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap();
            let shifts = launch_index(&ops, FoldGrouping::Split);
            let consume_groups: Vec<_> = shifts.iter().filter_map(|s| s.tp).collect();
            assert_eq!(
                consume_groups.len(),
                CollectiveKind::ReduceScatter.consume_groups::<T>() as usize
                    + CollectiveKind::AllGather.consume_groups::<T>() as usize,
                "one launch group per (collective, rank) consume — each kind's law"
            );
            let mut ranks: Vec<u32> = consume_groups.iter().map(|c| c.plays_at.get()).collect();
            ranks.sort_unstable();
            assert_eq!(
                ranks,
                (0..T::RANKS)
                    .flat_map(|r| std::iter::repeat_n(r, 2))
                    .collect::<Vec<_>>(),
                "each rank plays the scatter's consume and the gather's"
            );
        }
        at_every_world!(check);
    }

    /// ⭐ THE ALL-GATHER, THROUGH THE DOOR, AT EVERY WORLD: the vocabulary projection's gather is
    /// ONE consume group PER RANK — `W` block copies, every rank's block to its columns — and each
    /// rank's pipeline plays its own group alone: a send to every peer, a wait on every peer.
    #[test]
    fn an_all_gather_is_one_consume_group_per_rank() {
        use crate::bundle_code::collective::{CbStep, CollectiveKind, cb_pipeline};
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_superdsc;
        use crate::lower_subtile_tape_to_superdsc::{FoldGrouping, launch_index};
        use ktir_superdsc::ktir_node::ActiveCap;
        use scratchy_subtile::fixtures::vocab_projection;
        use scratchy_subtile::subtile_ir::lower_region;
        use scratchy_subtile::tensor_parallel::CollectiveKind as Shared;

        fn check<T: Tp>() {
            let n = T::RANKS as usize;
            let b = tp_bake::<T>(&vocab_projection(2048, 8192), SPYRE_PREFILL_SETTLE).unwrap();
            let kinds: Vec<Shared> = b.sharded.collectives.iter().map(|c| c.kind).collect();
            assert_eq!(kinds, vec![Shared::AllGather], "the result is gathered");
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = [2u32].into_iter().collect();
            let (ops, _) = lower_graph_to_superdsc::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_row_one_request(&ir),
                crate::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap();
            let shifts = launch_index(&ops, FoldGrouping::Split);
            let consumes: Vec<_> = shifts.iter().filter_map(|s| s.tp).collect();
            assert_eq!(consumes.len(), n, "one consume group per rank");
            assert!(
                consumes
                    .iter()
                    .all(|c| c.exchange.kind() == CollectiveKind::AllGather)
            );
            let groups: Vec<crate::bundle_code::LaunchGroup<'static, T>> = shifts
                .iter()
                .map(|kv| crate::bundle_code::LaunchGroup {
                    kv: *kv,
                    ..Default::default()
                })
                .collect();
            for id in ranks::<T>() {
                let steps: Vec<CbStep<T>> = cb_pipeline(&groups, id).collect();
                let count = |f: fn(&CbStep<T>) -> bool| steps.iter().filter(|s| f(s)).count();
                assert_eq!(
                    (
                        count(|s| matches!(s, CbStep::Send { .. })),
                        count(|s| matches!(s, CbStep::Wait { .. }))
                    ),
                    (n - 1, n - 1),
                    "world {n}: rank {} sends to and waits on every peer once",
                    id.get()
                );
                assert_eq!(
                    steps.len(),
                    groups.len() - (n - 1) + 2 * (n - 1),
                    "every other rank's consume is skipped"
                );
            }
        }
        at_every_world!(check);
    }

    /// Core 0's start address of every tensor a descriptor states, in its `scheduleTree_` order.
    fn core0_starts(v: &serde_json::Value, out: &mut Vec<u64>) {
        match v {
            serde_json::Value::Object(m) => {
                for (k, x) in m {
                    if k == "startAddressCoreCorelet_" {
                        if let Some(s) = x
                            .get("data_")
                            .and_then(|d| d.get("[0, 0, 0]"))
                            .and_then(|s| s.as_str())
                            .and_then(|s| s.parse::<u64>().ok())
                        {
                            out.push(s);
                        }
                    } else {
                        core0_starts(x, out);
                    }
                }
            }
            serde_json::Value::Array(a) => a.iter().for_each(|x| core0_starts(x, out)),
            _ => {}
        }
    }

    /// Every `startAddressCoreCorelet_.data_` value under `v`.
    fn collect_starts(v: &serde_json::Value, out: &mut Vec<u64>) {
        match v {
            serde_json::Value::Object(m) => {
                for (k, x) in m {
                    if k == "startAddressCoreCorelet_" {
                        if let Some(d) = x.get("data_").and_then(|d| d.as_object()) {
                            out.extend(d.values().filter_map(|s| s.as_str()?.parse::<u64>().ok()));
                        }
                    } else {
                        collect_starts(x, out);
                    }
                }
            }
            serde_json::Value::Array(a) => a.iter().for_each(|x| collect_starts(x, out)),
            _ => {}
        }
    }

    /// The `numCoresUsed_` of every descriptor one rank's consume group renders to.
    fn rank_group_cores<T: Tp>(ops: &[ktir_superdsc::emit::EmittedOp<T>], rank: u32) -> Vec<u64> {
        ops.iter()
            .filter(|e| e.tp_consume.is_some_and(|c| c.plays_at.get() == rank))
            .filter_map(|e| e.op.as_ref().map(|d| u64::from(d.work.cores())))
            .collect()
    }

    /// Every core-0 start address of the descriptors one rank's consume group renders to.
    fn rank_group_starts<T: Tp>(
        ops: &[ktir_superdsc::emit::EmittedOp<T>],
        rank: u32,
        each: bool,
    ) -> Vec<Vec<u64>> {
        use crate::lower_subtile_tape_to_superdsc::{FoldGrouping, render_dxp_input};
        let group: Vec<_> = ops
            .iter()
            .filter(|e| e.tp_consume.is_some_and(|c| c.plays_at.get() == rank))
            .map(|e| e.shallow_copy())
            .collect();
        let rendered = render_dxp_input(&group, FoldGrouping::Split);
        let mut out = Vec::new();
        for g in &rendered {
            for (_, trip) in &g.trips {
                let v = serde_json::to_value(trip).unwrap();
                let mut firsts = Vec::new();
                if each {
                    collect_starts(&v, &mut firsts);
                } else {
                    core0_starts(&v, &mut firsts);
                }
                out.push(firsts);
            }
        }
        out
    }

    /// ⭐ THE STATIC AUDIT (#1007 §5), AT EVERY WORLD — the ALL-REDUCE path, at a width that does
    /// not split: every partner's block a rank's round consumes
    /// read is addressed, in the very input dxp compiles, at its TYPED placement
    /// (`SEGMENT_OFFSETS[segment]` plus the offset, the emitter's own segment law), once per core the
    /// reading descriptor runs on; the rank's OWN block, and every peer that is no round's partner,
    /// are never read. (Compiled by hand with `dxp_standalone` through the `dump_tp_consume_sdsc`
    /// example. The reduce-scatter path has its own audit below,
    /// [`each_scatter_consume_reads_each_peers_block_at_its_typed_placement`].)
    #[test]
    fn each_consume_reads_its_partners_blocks_at_their_typed_placement() {
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_superdsc;
        use ktir_superdsc::ktir_node::ActiveCap;
        use ktir_superdsc::wire::SEGMENT_OFFSETS;
        use scratchy_subtile::fixtures::mlp_sublayer;
        use scratchy_subtile::subtile_ir::lower_region;

        fn check<T: Tp>() {
            let b = tp_bake::<T>(&mlp_sublayer(2112, 8192), SPYRE_DECODE_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = [2u32, 3, 4].into_iter().collect();
            let (ops, layout) = lower_graph_to_superdsc::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_row_one_request(&ir),
                crate::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap();
            let cut = ops.iter().find_map(|e| e.tp_consume).unwrap().cut;
            let at = |tid: u32| {
                let p = layout.placements[&tid];
                (SEGMENT_OFFSETS[p.segment] + p.offset.get(), p.size)
            };
            for me in ranks::<T>() {
                let starts: Vec<u64> = rank_group_starts(&ops, me.get(), true)
                    .into_iter()
                    .flatten()
                    .collect();
                assert!(
                    !starts.is_empty(),
                    "rank {}'s consume states no address",
                    me.get()
                );
                let partners: Vec<_> = ktir_superdsc::collective::pairwise_rounds::<T>()
                    .map(|round| me.partner(round))
                    .collect();
                for s in ranks::<T>() {
                    let (want, size) = at(cut.block_tid(s));
                    let reads: Vec<u64> = starts
                        .iter()
                        .copied()
                        .filter(|a| (want..want + size).contains(a))
                        .collect();
                    if !partners.contains(&s) {
                        assert!(
                            reads.is_empty(),
                            "world {}: rank {} reads rank {}'s block, no round's partner",
                            T::RANKS,
                            me.get(),
                            s.get()
                        );
                    } else {
                        assert!(
                            reads.contains(&want),
                            "world {}: rank {} reads rank {}'s block from its first byte",
                            T::RANKS,
                            me.get(),
                            s.get()
                        );
                        // One start per core of the one consume descriptor that reads this
                        // block: an elementwise consume spends the cores its bytes pay for
                        // (`CoreBudget::for_bytes`), so that count is its own `numCoresUsed_`,
                        // and every core reads its slice from inside the block.
                        let cores = rank_group_cores(&ops, me.get());
                        let all_same = cores.windows(2).all(|w| w[0] == w[1]);
                        assert!(
                            all_same && cores.first() == Some(&(reads.len() as u64)),
                            "world {}: rank {} reads rank {}'s block at {} starts — one per core \
                             of the consume descriptor reading it ({cores:?})",
                            T::RANKS,
                            me.get(),
                            s.get(),
                            reads.len()
                        );
                    }
                }
            }
        }
        at_every_world!(check);
    }

    /// ⭐ THE REDUCE-SCATTER'S STATIC AUDIT, AT EVERY WORLD — the all-reduce's audit's companion
    /// (above), at a width that splits: every peer's block the scatter's consume sums — `q_s`,
    /// rank `s`'s partial of `me`'s own column block — is addressed, in the very input dxp
    /// compiles, at its TYPED placement (`SEGMENT_OFFSETS[segment]` plus the offset, the emitter's
    /// own segment law), from its first byte; and the rank's OWN block is never addressed at all:
    /// `q_me` comes from the operand, and no pair's sum lands in `me`'s own leg.
    #[test]
    fn each_scatter_consume_reads_each_peers_block_at_its_typed_placement() {
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_superdsc;
        use ktir_superdsc::collective::CollectiveKind;
        use ktir_superdsc::ktir_node::ActiveCap;
        use ktir_superdsc::wire::SEGMENT_OFFSETS;
        use scratchy_subtile::fixtures::mlp_sublayer;
        use scratchy_subtile::subtile_ir::lower_region;

        fn check<T: Tp>() {
            let b = tp_bake::<T>(&mlp_sublayer(2048, 8192), SPYRE_PREFILL_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = [2u32, 3, 4].into_iter().collect();
            let (ops, layout) = lower_graph_to_superdsc::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_row_one_request(&ir),
                crate::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap();
            let cut = ops
                .iter()
                .filter_map(|e| e.tp_consume)
                .find(|c| c.exchange.kind() == CollectiveKind::ReduceScatter)
                .unwrap()
                .cut;
            let at = |tid: u32| {
                let p = layout.placements[&tid];
                SEGMENT_OFFSETS[p.segment] + p.offset.get()
            };
            for me in ranks::<T>() {
                let starts: Vec<u64> = rank_group_starts(&ops, me.get(), true)
                    .into_iter()
                    .flatten()
                    .collect();
                assert!(
                    !starts.is_empty(),
                    "rank {}'s consume states no address",
                    me.get()
                );
                for s in ranks::<T>() {
                    let want = at(cut.block_tid(s));
                    let addressed = starts.contains(&want);
                    assert_eq!(
                        addressed,
                        s != me,
                        "world {}: rank {} {} rank {}'s block at its typed placement — every \
                         peer's summed, the rank's own never addressed",
                        T::RANKS,
                        me.get(),
                        if addressed {
                            "addresses"
                        } else {
                            "does not address"
                        },
                        s.get()
                    );
                }
            }
        }
        at_every_world!(check);
    }

    /// ⭐ THE GATHER'S STATIC AUDIT, AT EVERY WORLD: in the input dxp compiles, rank `me`'s consume
    /// group writes EVERY rank's block at the output's columns `s · lc` — its own from its operand,
    /// each peer's from the first byte of that peer's window block — every address at its typed
    /// placement (a column block of a one-row fp16 tensor starts `col · 2` bytes in).
    #[test]
    fn each_ranks_gather_writes_every_block_at_its_columns() {
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_superdsc;
        use ktir_superdsc::ktir_node::ActiveCap;
        use ktir_superdsc::wire::SEGMENT_OFFSETS;
        use scratchy_subtile::fixtures::vocab_projection;
        use scratchy_subtile::subtile_ir::{SubOp, lower_region};

        fn check<T: Tp>() {
            let v = 8192u64;
            let lc = v / u64::from(T::RANKS);
            let b = tp_bake::<T>(&vocab_projection(2048, v as u32), SPYRE_PREFILL_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = [2u32].into_iter().collect();
            let (ops, layout) = lower_graph_to_superdsc::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_row_one_request(&ir),
                crate::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap();
            let at = |tid: u32| {
                let p = layout.placements[&tid];
                SEGMENT_OFFSETS[p.segment] + p.offset.get()
            };
            let cut = ops.iter().find_map(|e| e.tp_consume).unwrap().cut;
            let out = at(ir.result.index() as u32);
            let local = at(ir
                .nodes
                .iter()
                .find(|n| matches!(n.op, SubOp::AllGather { .. }))
                .unwrap()
                .inputs[0]
                .tensor
                .index() as u32);
            for me in ranks::<T>() {
                let mut copies: Vec<(u64, u64)> = rank_group_starts(&ops, me.get(), false)
                    .into_iter()
                    .filter_map(|f| match f[..] {
                        [src, dst] => Some((src, dst)),
                        _ => None,
                    })
                    .collect();
                copies.sort_unstable();
                let mut want: Vec<(u64, u64)> = ranks::<T>()
                    .map(|s| {
                        let src = if s == me { local } else { at(cut.block_tid(s)) };
                        (src, out + u64::from(s.get()) * lc * 2)
                    })
                    .collect();
                want.sort_unstable();
                assert_eq!(
                    copies,
                    want,
                    "world {}: rank {} must place every rank's block at that rank's columns",
                    T::RANKS,
                    me.get()
                );
            }
        }
        at_every_world!(check);
    }

    /// ⭐ THE SEND'S STATIC AUDIT, AT EVERY WORLD — the ALL-REDUCE path, at a width that does not
    /// split: the F-sends move what the consume names — the
    /// partial, as one fragment from its first byte, all of it — and every rank's consume, in the
    /// very input dxp compiles, reads that partial at the SAME typed placement. So the bytes a rank's
    /// sends take from its card are the bytes its own consume adds. (The reduce-scatter path has its
    /// own audit below, [`the_scatter_sends_move_each_peers_own_block`].)
    #[test]
    fn the_sends_move_the_partial_the_consume_reads() {
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_superdsc;
        use ktir_superdsc::ktir_node::ActiveCap;
        use ktir_superdsc::wire::SEGMENT_OFFSETS;
        use scratchy_subtile::fixtures::mlp_sublayer;
        use scratchy_subtile::subtile_ir::{SubOp, lower_region};

        fn check<T: Tp>() {
            let b = tp_bake::<T>(&mlp_sublayer(2112, 8192), SPYRE_DECODE_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = [2u32, 3, 4].into_iter().collect();
            let (ops, layout) = lower_graph_to_superdsc::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_row_one_request(&ir),
                crate::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap();
            let partial = ir
                .nodes
                .iter()
                .find(|n| matches!(n.op, SubOp::AllReduce))
                .unwrap()
                .inputs[0]
                .tensor
                .index() as u32;
            let p = layout.placements[&partial];
            let at_partial = SEGMENT_OFFSETS[p.segment] + p.offset.get();
            for me in ranks::<T>() {
                let c = ops
                    .iter()
                    .filter_map(|e| e.tp_consume)
                    .find(|c| c.plays_at == me)
                    .unwrap();
                assert_eq!(c.operand, ktir_superdsc::place::PlaceId::Act(partial));
                assert_eq!(
                    c.fragment.byte_offset(),
                    0,
                    "one fragment, from its first byte"
                );
                assert_eq!(c.fragment.bytes().get(), p.size, "the whole partial");
                let firsts: Vec<u64> = rank_group_starts(&ops, me.get(), false)
                    .into_iter()
                    .flatten()
                    .collect();
                assert!(
                    firsts.contains(&at_partial),
                    "world {}: rank {}'s consume reads its partial at its typed placement",
                    T::RANKS,
                    me.get()
                );
            }
        }
        at_every_world!(check);
    }

    /// ⭐ THE SCATTER'S SEND'S STATIC AUDIT, AT EVERY WORLD — the all-reduce's audit's companion
    /// (above), at a width that splits: the F-sends move each peer's OWN column block of the
    /// operand — peer `p`'s `[rows, lc]` at column `p · lc`, `p · lc · 2` bytes into the operand's
    /// typed placement — and the consume's own copy reads `q_me`, `me`'s block of the same
    /// operand, at that same placement. So the bytes a rank's sends take from its card are the
    /// bytes its peers' consumes sum, and its own consume sums the bytes its peers send it.
    #[test]
    fn the_scatter_sends_move_each_peers_own_block() {
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_superdsc;
        use ktir_superdsc::collective::CollectiveKind;
        use ktir_superdsc::ktir_node::ActiveCap;
        use ktir_superdsc::wire::SEGMENT_OFFSETS;
        use scratchy_subtile::fixtures::mlp_sublayer;
        use scratchy_subtile::subtile_ir::{SubOp, lower_region};

        fn check<T: Tp>() {
            let b = tp_bake::<T>(&mlp_sublayer(2048, 8192), SPYRE_PREFILL_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = [2u32, 3, 4].into_iter().collect();
            let (ops, layout) = lower_graph_to_superdsc::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_row_one_request(&ir),
                crate::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap();
            let partial = ir
                .nodes
                .iter()
                .find(|n| matches!(n.op, SubOp::ReduceScatter { .. }))
                .unwrap()
                .inputs[0]
                .tensor
                .index() as u32;
            let p = layout.placements[&partial];
            let at_partial = SEGMENT_OFFSETS[p.segment] + p.offset.get();
            let lc = 2048 / T::RANKS;
            for me in ranks::<T>() {
                let c = ops
                    .iter()
                    .filter_map(|e| e.tp_consume)
                    .find(|c| {
                        c.exchange.kind() == CollectiveKind::ReduceScatter && c.plays_at == me
                    })
                    .unwrap();
                assert_eq!(c.operand, ktir_superdsc::place::PlaceId::Act(partial));
                assert_eq!(
                    c.fragment.byte_offset(),
                    0,
                    "the consume covers the whole partial"
                );
                assert_eq!(c.fragment.bytes().get(), p.size, "the whole partial");
                for peer in ranks::<T>() {
                    let f = c.send_fragment(peer);
                    assert_eq!(
                        (f.first_col(), f.cols(), f.rows()),
                        (peer.get() * lc, lc, 1),
                        "world {}: rank {}'s send to {} moves {}'s own column block",
                        T::RANKS,
                        me.get(),
                        peer.get(),
                        peer.get()
                    );
                    assert_eq!(f.byte_offset(), u64::from(peer.get() * lc) * 2);
                    assert_eq!(f.bytes().get(), u64::from(lc) * 2, "one block of one row");
                }
                // The consume's own copy reads `q_me` — `me`'s block of the operand — at its
                // typed placement: the sends and the sums read the same bytes.
                let firsts: Vec<u64> = rank_group_starts(&ops, me.get(), false)
                    .into_iter()
                    .flatten()
                    .collect();
                assert!(
                    firsts.contains(&(at_partial + u64::from(me.get() * lc) * 2)),
                    "world {}: rank {}'s copy reads its own block of the operand at its typed \
                     placement",
                    T::RANKS,
                    me.get()
                );
            }
        }
        at_every_world!(check);
    }

    /// ⭐ THE KTIR PATH GROUPS A CONSUME THE SAME WAY, AT EVERY WORLD: `ktir_groups` makes one group
    /// per program, except a consume's programs, which are ONE group per rank — a rank's gather is
    /// every block's copy, and splitting them would put a send and a wait per peer in front of each
    /// (the extra waits would never be answered). So each rank still sends to and waits on each
    /// peer once.
    #[test]
    fn the_ktir_path_makes_one_group_per_rank_of_a_gather() {
        use crate::bundle_code::collective::{CbStep, cb_pipeline};
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_ktir;
        use crate::lower_subtile_tape_to_superdsc::{FoldGrouping, ktir_groups};
        use ktir_superdsc::ktir_node::ActiveCap;
        use scratchy_subtile::fixtures::vocab_projection;
        use scratchy_subtile::subtile_ir::lower_region;

        fn check<T: Tp>() {
            let n = T::RANKS as usize;
            let b = tp_bake::<T>(&vocab_projection(2048, 8192), SPYRE_PREFILL_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = [2u32].into_iter().collect();
            let (ops, _) = lower_graph_to_ktir::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_row_one_request(&ir),
                crate::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap();
            let groups = ktir_groups(&ops, FoldGrouping::Split, None).unwrap();
            let consumes: Vec<_> = groups.iter().filter(|g| g.kv.tp.is_some()).collect();
            assert_eq!(consumes.len(), n, "one consume group per rank");
            assert!(
                consumes.iter().all(|g| g.programs.len() == n),
                "each holds its rank's {n} block copies"
            );
            for id in ranks::<T>() {
                let steps: Vec<CbStep<T>> = cb_pipeline(&groups, id).collect();
                let count = |f: fn(&CbStep<T>) -> bool| steps.iter().filter(|s| f(s)).count();
                assert_eq!(
                    (
                        count(|s| matches!(s, CbStep::Send { .. })),
                        count(|s| matches!(s, CbStep::Wait { .. }))
                    ),
                    (n - 1, n - 1),
                    "rank {} sends to and waits on every peer once",
                    id.get()
                );
            }
        }
        at_every_world!(check);
    }

    /// ⭐ THE BAKE'S BUDGET COUNTS WHAT THE LOWERING EMITS, AT EVERY WORLD: one all-reduce (at a
    /// width that does not split), one gather, and the splitting width's reduce-scatter with the
    /// gather after it, lowered through the KTIR path to the launch groups a bake inventories,
    /// counted by the budget's own [`WorldGroups`](crate::superdsc_bake::WorldGroups) — one
    /// collective of the kind, exactly its law's consume groups, a verdict that passes; and one
    /// consume group short of the law is refused naming the world, the kind and both counts.
    #[test]
    fn the_budget_counts_each_collectives_consume_groups_by_its_worlds_law() {
        use crate::lower_subtile_tape_to_ktir::lower_graph_to_ktir;
        use crate::lower_subtile_tape_to_superdsc::{FoldGrouping, ktir_groups};
        use crate::superdsc_bake::{BakeBudget, CollectiveGroups, WorldGroups};
        use ktir_superdsc::collective::CollectiveKind;
        use ktir_superdsc::ktir_node::ActiveCap;
        use scratchy_subtile::fixtures::{mlp_sublayer, vocab_projection};
        use scratchy_subtile::subtile_ir::lower_region;

        fn groups_of<T: Tp>(
            input: &LoweringInput,
            weights: &[u32],
            settle: PartialSettle,
        ) -> Vec<crate::bundle_code::LaunchGroup<'static, T>> {
            let b = tp_bake::<T>(input, settle).unwrap();
            let ir = lower_region(&b.sharded.local, std::num::NonZeroU32::new(128).unwrap());
            let weight_ids: std::collections::HashSet<u32> = weights.iter().copied().collect();
            let (ops, _) = lower_graph_to_ktir::<T, _>(
                &ir,
                &weight_ids,
                ActiveCap::FULL,
                false,
                one_row_one_request(&ir),
                crate::superdsc_bake::ModelName::new("fixture"),
            )
            .unwrap();
            ktir_groups(&ops, FoldGrouping::Split, None).unwrap()
        }

        fn check<T: Tp>() {
            for (kind, groups) in [
                (
                    CollectiveKind::AllReduce,
                    groups_of::<T>(&mlp_sublayer(2112, 8192), &[2, 3, 4], SPYRE_DECODE_SETTLE),
                ),
                (
                    CollectiveKind::AllGather,
                    groups_of::<T>(&vocab_projection(2048, 8192), &[2], SPYRE_PREFILL_SETTLE),
                ),
            ] {
                let mut counted = WorldGroups::<T>::default();
                groups.iter().for_each(|g| counted.count(g));
                let law = kind.consume_groups::<T>() as usize;
                assert_eq!(
                    counted.of(kind),
                    CollectiveGroups {
                        collectives: 1,
                        groups: law
                    },
                    "world {}: one {kind:?}, its law's consume groups",
                    T::RANKS
                );
                assert_eq!(counted.collective(), law, "no other kind's consume");
                assert_eq!(counted.total(), groups.len());
                assert_eq!(BakeBudget::world_verdict("fixture", 1, &counted), Ok(()));

                // One consume group short — the last rank's last exchange dropped.
                let mut short = WorldGroups::<T>::default();
                let last = groups.iter().rposition(|g| g.kv.tp.is_some()).unwrap();
                groups
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != last)
                    .for_each(|(_, g)| short.count(g));
                let refusal = BakeBudget::world_verdict("fixture", 1, &short).unwrap_err();
                let named = format!(
                    "the {}-rank world's 1 {kind:?} collective(s) lowered to {} consume \
                     group(s), where the world's law is {law} per collective ({law} total)",
                    T::RANKS,
                    law - 1
                );
                assert!(refusal.contains(&named), "{refusal}");
            }

            // The splitting width: ONE reduce-scatter and the gather after it, each one collective
            // of its kind at its own law — and the short refusal names the kind whose group was
            // dropped (the gather's last rank, the launch order's last consume).
            let groups =
                groups_of::<T>(&mlp_sublayer(2048, 8192), &[2, 3, 4], SPYRE_PREFILL_SETTLE);
            let mut counted = WorldGroups::<T>::default();
            groups.iter().for_each(|g| counted.count(g));
            let scatter_law = CollectiveKind::ReduceScatter.consume_groups::<T>() as usize;
            let gather_law = CollectiveKind::AllGather.consume_groups::<T>() as usize;
            assert_eq!(
                counted.of(CollectiveKind::ReduceScatter),
                CollectiveGroups {
                    collectives: 1,
                    groups: scatter_law
                },
                "world {}: one reduce-scatter, its law's consume groups",
                T::RANKS
            );
            assert_eq!(
                counted.of(CollectiveKind::AllGather),
                CollectiveGroups {
                    collectives: 1,
                    groups: gather_law
                },
                "world {}: the scatter's gather, its law's consume groups",
                T::RANKS
            );
            assert_eq!(
                counted.collective(),
                scatter_law + gather_law,
                "no other kind's consume"
            );
            assert_eq!(counted.total(), groups.len());
            assert_eq!(BakeBudget::world_verdict("fixture", 1, &counted), Ok(()));
            let mut short = WorldGroups::<T>::default();
            let last = groups.iter().rposition(|g| g.kv.tp.is_some()).unwrap();
            groups
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != last)
                .for_each(|(_, g)| short.count(g));
            let refusal = BakeBudget::world_verdict("fixture", 1, &short).unwrap_err();
            let named = format!(
                "the {}-rank world's 1 {:?} collective(s) lowered to {} consume \
                 group(s), where the world's law is {} per collective ({} total)",
                T::RANKS,
                CollectiveKind::AllGather,
                gather_law - 1,
                gather_law,
                gather_law
            );
            assert!(refusal.contains(&named), "{refusal}");
        }
        at_every_world!(check);
    }

    /// The window's placement, at every world: a sharded forward's layout carries one block per
    /// (cut, sender) in the weight segment's base region — equal, adjacent, in order, sized by the
    /// plan's own law — above every weight; an unsharded forward's layout has none.
    #[test]
    fn a_sharded_layout_places_one_block_per_sender_above_the_weights() {
        use crate::bundle_code::collective::{WINDOW_CUTS, WindowCut};
        use crate::lower_subtile_tape_to_superdsc::compute_bundle_layout;
        use ktir_superdsc::placement::SegRole;
        use scratchy_subtile::subtile_ir::lower_region;

        // The MLP sublayer: one all-reduce after down, and no attention — the window's placement is
        // the collective's, so a fixture whose cache the paged layout would refuse proves nothing
        // more about it. Its gemm weights: gate, up, down.
        use scratchy_subtile::fixtures::mlp_sublayer;
        let weight_ids: std::collections::HashSet<u32> = [2u32, 3, 4].into_iter().collect();
        fn layout_of<T: Tp>(
            weight_ids: &std::collections::HashSet<u32>,
        ) -> ktir_superdsc::placement::BundleLayout {
            let nb = std::num::NonZeroU32::new(128).unwrap();
            let b = tp_bake::<T>(&mlp_sublayer(2048, 8192), SPYRE_PREFILL_SETTLE).unwrap();
            let ir = lower_region(&b.sharded.local, nb);
            compute_bundle_layout::<T, _>(
                &ir,
                &crate::routed_block::RoutedBlocks::default(),
                weight_ids,
                scratchy_triton_splice::PagedRows::Sequence,
                &[],
                &Default::default(),
                one_row_one_request(&ir),
            )
            .expect("the sublayer lays out")
        }
        let rank0 = Rank::<TpWorld<1>>::of::<0>();
        assert!(
            !layout_of::<TpWorld<1>>(&weight_ids)
                .placements
                .contains_key(&WindowCut::ALL[0].block_tid(rank0))
        );
        fn check<T: Tp>(weight_ids: &std::collections::HashSet<u32>) {
            let layout = layout_of::<T>(weight_ids);
            let blocks: Vec<u32> = (0..WINDOW_CUTS)
                .flat_map(|c| ranks::<T>().map(move |r| WindowCut::ALL[c].block_tid(r)))
                .collect();
            let first = layout.placements[&blocks[0]];
            assert_eq!(first.segment, SegRole::Weight.segment());
            // `first.offset` is a `FlitOffset`: on the 128 B grid by its mint, not by this check.
            let hidden = CollectiveOperand::new(CollectiveRows::Tokens, 2048);
            assert_eq!(
                first.size,
                hidden.block_bytes(),
                "the down projection's all-reduce"
            );
            for (i, tid) in blocks.iter().enumerate() {
                let p = layout.placements[tid];
                assert_eq!((p.segment, p.bank, p.size), (first.segment, 0, first.size));
                assert_eq!(
                    p.offset.get(),
                    first.offset.get() + i as u64 * first.size,
                    "block {i}"
                );
            }
            let weights_end = layout
                .placements
                .values()
                .filter(|p| !blocks.contains(&p.tid) && p.segment == first.segment)
                .map(|p| p.offset.get() + p.size)
                .max()
                .unwrap_or(0);
            assert!(
                first.offset.get() >= weights_end,
                "the window overlaps a weight"
            );
        }
        check::<TpWorld<2>>(&weight_ids);
        check::<TpWorld<4>>(&weight_ids);
        check::<TpWorld<8>>(&weight_ids);
    }
}
