//! THE op registry — the single declaration site for the facts of THE op vocabulary,
//! [`crate::subtile_ir::SubOp`].
//!
//! Every fact a consumer needs about an op beyond its prose docs — its kind, its name, its
//! operand arity and its output-width rule — is declared ONCE here as an X-macro row, for the op
//! as the front end states it and as a lowered node performs it alike (the two are one enum, at
//! two [`crate::subtile_ir::OpStage`]s). Consumers (the IR validator, `lower_region`'s output
//! widths, the fixtures, per-target fusion tables keyed on [`SubOpKind`], refusal messages) each
//! invoke [`crate::for_each_subop!`] with their own callback and generate their site from the
//! same rows.
//!
//! Adding an op = adding its variant (with its prose docs) and ONE row here. Every generated
//! match is exhaustive over the enum, so a variant without a row is a compile error at the
//! generated site, not a silently-unhandled case nine files away. This exists because a previous
//! attempt at a cross-target unification wrote each of these facts by hand at every site: one op
//! touched nine files, and every slot bug of that branch traced to one site disagreeing with
//! another.
//!
//! Row grammar: `Kind [<pattern>] arity = (|n| <bool over n>), cols = <class>;`
//! - `Kind` names the op in [`SubOpKind`] and in [`crate::subtile_ir::SubOp::name`]; for a
//!   variant with fields it is the variant's own name.
//! - The pattern is a real match pattern, so an elementwise kind (`Elementwise(EwKind::Silu)`) is
//!   a row in its own right rather than a special case the consumer has to unpack.
//! - `arity` is a closure-form predicate over the operand count (the binder is declared IN the
//!   row so macro hygiene ties it to the body).
//! - `cols` is one of (bracketed so it stays one macro token tree):
//!   - `[in0]` — shape-preserving: output width = `inputs[0]` width;
//!   - `[in1]` — output width = `inputs[1]` width (GDN's z operand);
//!   - `[one]` — one column per row (a row reduction);
//!   - `[ustick]` — the SENUINT32 index stick's width (`CHAIN_IDX_BLOCK`,
//!     the chained head's out-stick class — one derivation with the mint and
//!     the host reference, so the stick width cannot drift between them);
//!   - `[field f]` — output width is the op's own field `f`;
//!   - `[nz f]` — the op's own non-zero count field `f` (`.get()`);
//!   - `[pairs in0 k]` / `[pairs f k]` — `(token, expert)` pair rows laid out `[m, k·w]`, `w` the
//!     width of operand 0 or of the op's field `f`, `k` the op's top-k field;
//!   - `[bank f w]` — output width is the width `w` of the expert bank the op's field `f` holds
//!     (`f.bank.w`, a [`crate::subtile_ir::MoeBank`] extent);
//!   - `[q_width_masked attention mask]` — the query width of the attention class the op's
//!     mask names (the class off the op's own `attention` facts);
//!   - `[q_width_base attention]` — the query width of the op's base attention class.
//! - `rows` is the same shape of fact for the output ROW count — which op row law a step obeys:
//!   - `[in0]` — shape-preserving: output rows = `inputs[0]`'s REGISTERED rows. The token count
//!     `m` and the true row count diverge exactly once a per-head `Reshape` view enters the chain
//!     (`[m, heads·hd] → [m·heads, hd]` multiplies rows through every consumer until the
//!     flatten-back divides them away), so the row scale is carried by the TENSORS and inherited
//!     through operand 0 — never re-read from `m`, which the bridge stamps with the token count
//!     for every op alike.
//!   - `[m]` — the op's output rows ARE the token count: the host-staged loads (no operand to
//!     inherit), the KV codec's packed stores (operand 0 is a cache/prefix source whose rows are
//!     capacity, not tokens), and the MoE expansion ops (their pair rows are the target's to
//!     derive; the registry's own `[pairs]` cols class lays them out `[m, k·w]`).
//!   - Reshape needs no `rows` class: its rows follow from its own payload relative to the token
//!     count (`m · mult / div`), the one op the front end states a scale for.
//!
//!   - `[in k]` — the op's operand `k` is its GEMM WEIGHT (the operand a target re-tiles/stages
//!     as a weight buffer): MatmulTile/RouterLogits at 1, the gathered pair gemms at 2;
//!   - `[none]` — the op has no gemm-weight operand (a norm's gain, a router bias, an attention
//!     sink and every non-gemm weight reader are NOT gemm weights — they stage by their own
//!     paths, so classifying them here would make the bake refuse them).
//!
//! - `tp` is the op's SHARDING RULE, the one fact tensor parallelism reads
//!   (`crate::tensor_parallel::TpRule`, whose variants these classes name):
//!   - `[contract]` — operand 0 is contracted against the gemm weight's K rows;
//!   - `[linear]` — channel-local and linear in every activation operand, so a partial sum
//!     passes through it;
//!   - `[pointwise]` — channel-local but not linear;
//!   - `[rowwise]` — reduces over each row's whole column extent;
//!   - `[heads]` — local to an attention head (rotary, the KV writers, attention);
//!   - `[view]` — re-lays rows against columns (the per-head reshape);
//!   - `[collective]` — the analysis's own output;
//!   - `[whole]` — no rule: whole operands in, whole value out, weights replicated. It is
//!     the correct default for any op, so an op without a rule costs collectives, never
//!     correctness.
//!
//! Rows after `@expansion` are the ops one construct expands to (an arch-level MoE block, or the KV
//! codec or sampled rows a target's facts insert); they also generate `expansion_ops!()`, the
//! pattern a target without them refuses by.

/// X-macro over every op of [`crate::subtile_ir::SubOp`]. Callbacks receive the full row list.
#[macro_export]
macro_rules! for_each_subop {
    ($cb:ident) => {
        $cb! {
            // 2 = [act, W] fp16 / affine; 3 = [act, W, w_scale] fp8 W8A8.
            MatmulTile [SubOp::MatmulTile { .. }] arity = (|n| n == 2 || n == 3),
                cols = [field n], rows = [in0], gemm_w = [in 1], tp = [contract];
            SumReduce [SubOp::SumReduce { .. }] arity = (|n| n >= 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [linear];
            // The one op with its own row scale: `m · mult / div`, stated by its payload.
            Reshape [SubOp::Reshape { .. }] arity = (|n| n == 1), cols = [field cols],
                rows = [scale rows], gemm_w = [none], tp = [view];
            Silu [SubOp::Elementwise(EwKind::Silu)] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [pointwise];
            Gelu [SubOp::Elementwise(EwKind::Gelu)] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [pointwise];
            QuickGelu [SubOp::Elementwise(EwKind::QuickGelu)] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [pointwise];
            GeluErf [SubOp::Elementwise(EwKind::GeluErf)] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [pointwise];
            Relu2 [SubOp::Elementwise(EwKind::Relu2)] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [pointwise];
            Mul [SubOp::Elementwise(EwKind::Mul)] arity = (|n| n == 2), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [pointwise];
            Add [SubOp::Elementwise(EwKind::Add)] arity = (|n| n == 2), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [linear];
            Sub [SubOp::Elementwise(EwKind::Sub)] arity = (|n| n == 2), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            BiasAdd [SubOp::Elementwise(EwKind::BiasAdd)] arity = (|n| n == 2), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [pointwise];
            ScalarMul [SubOp::ScalarMul { .. }] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [linear];
            SiluMul [SubOp::SiluMul] arity = (|n| n == 2), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [pointwise];
            RmsNorm [SubOp::RmsNorm { .. }] arity = (|n| n == 2), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [rowwise];
            RmsNormReduce [SubOp::RmsNormReduce { .. }] arity = (|n| n == 1), cols = [one],
                rows = [in0], gemm_w = [none], tp = [rowwise];
            RmsNormApply [SubOp::RmsNormApply { .. }] arity = (|n| n == 3), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [rowwise];
            RopeRotate [SubOp::RopeRotate { .. }] arity = (|n| n == 3), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [heads];
            // E.12: RopeAppend takes [K, cos, sin, V, K_cache, V_cache]
            // — the caches are per-layer PrefixK / PrefixV sources used
            // as TMA-store destinations for the new decode token's K/V.
            RopeAppend [SubOp::RopeAppend { .. }] arity = (|n| n == 6), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [heads];
            // `[K, V, K_cache, V_cache]`: the un-rotated writer.
            KvAppend [SubOp::KvAppend { .. }] arity = (|n| n == 4), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [heads];
            // `[Q, (K_seg, V_seg)...]`, optionally with a trailing
            // `[num_heads]` sinks weight source (gpt-oss attention
            // sinks — a 6th input read as a weight, not a K/V pair).
            AttnDecode [SubOp::AttnDecode { .. }] arity = (|n| (n >= 3 && n % 2 == 1) || n == 6),
                cols = [q_width_masked attention mask], rows = [in0], gemm_w = [none], tp = [heads];
            TanhSoftCap [SubOp::TanhSoftCap { .. }] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [pointwise];
            RmsNormUnit [SubOp::RmsNormUnit { .. }] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [rowwise];
            ScalarWeightMul [SubOp::ScalarWeightMul] arity = (|n| n == 2), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [linear];
            GateSplit [SubOp::GateSplit { .. }] arity = (|n| n == 1), cols = [field half_cols],
                rows = [in0], gemm_w = [none], tp = [whole];
            GateApply [SubOp::GateApply] arity = (|n| n == 2), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            Concat [SubOp::Concat { .. }] arity = (|n| n == 2), cols = [field cols],
                rows = [in0], gemm_w = [none], tp = [whole];
            GateScale [SubOp::GateScale] arity = (|n| n == 3), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            // Splash's DFlash2 drafter. The ring a draft attention reads and a context commit
            // writes is runtime-ambient per layer, as a GDN's state: no operand.
            CaptureHidden [SubOp::CaptureHidden { .. }] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            // `[x, dynamic, base]`, plus the residual for the finishing stage.
            DraftConv [SubOp::DraftConv { .. }] arity = (|n| n == 3 || n == 4), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            // `[qkv, q_norm, k_norm, cos, sin]`.
            DraftAttention [SubOp::DraftAttention { .. }] arity = (|n| n == 5),
                cols = [field width], rows = [in0], gemm_w = [none], tp = [whole];
            // `[kv, k_norm, cos, sin]`.
            DraftContextKv [SubOp::DraftContextKv { .. }] arity = (|n| n == 4), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            // `[context]`: its window is runtime-ambient per lane, its positions the forward's.
            DraftWindowStore [SubOp::DraftWindowStore] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            DraftWindowLoad [SubOp::DraftWindowLoad] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            // `[logits, selector, predecessor_codebook, successor_codebook]`.
            DraftSelect [SubOp::DraftSelect] arity = (|n| n == 4), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            // Host-staged: the buffer is delivered by the runtime, not by an operand — so there is
            // no operand to inherit rows from.
            LoadRows [SubOp::LoadRows { .. }] arity = (|n| n == 0), cols = [field width],
                rows = [m], gemm_w = [none], tp = [whole];
            // The index table is a runtime input, not an operand — hence ONE.
            EmbeddingGather [SubOp::EmbeddingGather { .. }] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            VisionRope [SubOp::VisionRope] arity = (|n| n == 2), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            VarlenAttention [SubOp::VarlenAttention { .. }] arity = (|n| n == 3), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            EncoderAttn [SubOp::EncoderAttn { .. }] arity = (|n| n == 3),
                cols = [q_width_base attention],
                rows = [in0], gemm_w = [none], tp = [whole];
            GatedDeltaNet [SubOp::GatedDeltaNet] arity = (|n| n == 5), cols = [in1], rows = [in0],
                gemm_w = [none], tp = [whole];
            Mamba2 [SubOp::Mamba2 { .. }] arity = (|n| n == 2), cols = [field inner],
                rows = [in0], gemm_w = [none], tp = [whole];
            Mean [SubOp::Mean] arity = (|n| n == 1), cols = [one], rows = [in0], gemm_w = [none],
                tp = [rowwise];
            // Multi-head latent attention. Its cache is runtime-ambient per layer, as a GDN's
            // state: no operand. The per-head matmul's weight is staged by its own path, not as
            // a gemm's.
            SliceCols [SubOp::SliceCols { .. }] arity = (|n| n == 1), cols = [field cols],
                rows = [in0], gemm_w = [none], tp = [whole];
            MlaRopeQ [SubOp::MlaRopeQ { .. }] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            // `[latent, k_pe]`: the output is the rotated key.
            MlaAppend [SubOp::MlaAppend { .. }] arity = (|n| n == 2), cols = [in1], rows = [in0],
                gemm_w = [none], tp = [whole];
            HeadMatmul [SubOp::HeadMatmul { .. }] arity = (|n| n == 2), cols = [field n],
                rows = [in0], gemm_w = [none], tp = [whole];
            // `[q_latent, q, k_pe]`: the output is as wide as the latent queries.
            MlaAttend [SubOp::MlaAttend { .. }] arity = (|n| n == 3), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            // Inserted by `tensor_parallel::shard` alone — never stated by a front end.
            AllReduce [SubOp::AllReduce] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [collective];
            AllGather [SubOp::AllGather { .. }] arity = (|n| n == 1), cols = [field cols],
                rows = [in0], gemm_w = [none], tp = [collective];
            // The token draw: one `[rows, PAD_V]` logits block, its four
            // per-row `[rows, 1]` seed word tables and per-row temperature
            // reciprocals, plus the twenty staged tables (functions of the
            // vocab alone — the periodic block pair, the lane pair, the two
            // widen tables, the pad law's offset row, the two-level ramp's
            // group pair, and the noise section's own eleven: the four i32
            // hash/fold constants, the lane table, the fold's five f32
            // constants, the fp16 clamp), out ONE `[rows, 64]` idx stick —
            // the output width is the device's own stick, never a shape read
            // (the whole row is one tile in, one stick out, every lane
            // equal). ⭐ NO ROW WORD in the key (the P3 localization
            // ruling, 2026-10-27): the seed quadruple is request-owned.
            Sample [SubOp::Sample { .. }] arity = (|n| n == 26), cols = [stick],
                rows = [in0], gemm_w = [none], tp = [whole];
            // The chained head's row gather: `[s_stick, l_stick, embed_matrix]` —
            // the s stick's rows out (one per request), `hidden` wide (the op's
            // own field, never a shape read). The matrix is read as DATA already
            // staged as the lm-head's gemm weight; classifying it gemm_w here
            // would double-stage it.
            EmbedRowGather [SubOp::EmbedRowGather { .. }] arity = (|n| n == 3),
                cols = [field hidden], rows = [in0], gemm_w = [none], tp = [whole];
            // The pick staged into the persistent chain placements through the
            // decompose tables: the fresh s-value stick out, one u32 stick wide
            // (`[ustick]` — CHAIN_IDX_BLOCK, the SENUINT32 stick), one row per
            // pick row (the write-through is GPU-only, RopeAppend's law).
            ChainStage [SubOp::ChainStage { .. }] arity = (|n| n == 5), cols = [ustick],
                rows = [in0], gemm_w = [none], tp = [whole];
            // A float8 KV writer's whole-tensor quantize: `[x]`, the writer's value operand, out at
            // its shape — an arena activation, so not an expansion row (an expansion op's output is
            // a runtime store off the arena).
            KvQuantize [SubOp::KvQuantize { .. }] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [encode];
            // The ops one construct expands to (a MoE block, a KV codec's steps, sampled rows) —
            // also generating `expansion_ops!()`, the pattern a target without them refuses by.
            @expansion
            // Operand 0 is the cache/prefix source the writer filled — its rows are capacity, not
            // this step's tokens. An un-rotated writer (`kv_append`, Nemotron-H) has no rotary
            // row, so its encode reads the cache alone.
            KvEncode [SubOp::KvEncode { .. }] arity = (|n| (1..=3).contains(&n)), cols = [one],
                rows = [m], gemm_w = [none], tp = [whole];
            KvStage [SubOp::KvStage { .. }] arity = (|n| n == 1), cols = [one], rows = [m],
                gemm_w = [none], tp = [whole];
            // `[q, out, packed_k, packed_v]`, optionally with the attention's
            // trailing `[num_heads]` sinks weight source (gpt-oss attention
            // sinks — the 5th input read as a weight, as the dense form's 6th).
            AttnPackedKv [SubOp::AttnPackedKv] arity = (|n| n == 4 || n == 5), cols = [in1],
                rows = [in0], gemm_w = [none], tp = [whole];
            RouterNorm [SubOp::RouterNorm { .. }] arity = (|n| n == 2), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            RouterLogits [SubOp::RouterLogits { .. }] arity = (|n| n == 2), cols = [nz experts],
                rows = [in0], gemm_w = [in 1], tp = [whole];
            RouteSoftmax [SubOp::RouteSoftmax] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            RouteSigmoidBias [SubOp::RouteSigmoidBias { .. }] arity = (|n| n == 2), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            RouteBias [SubOp::RouteBias { .. }] arity = (|n| n == 2), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            RouteArgsort [SubOp::RouteArgsort] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            RouteTopK [SubOp::RouteTopK { .. }] arity = (|n| n == 1), cols = [nz k], rows = [in0],
                gemm_w = [none], tp = [whole];
            RouteGatherScores [SubOp::RouteGatherScores] arity = (|n| n == 2), cols = [in1],
                rows = [in0], gemm_w = [none], tp = [whole];
            RouteScale [SubOp::RouteScale { .. }] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            RouteRenorm [SubOp::RouteRenorm] arity = (|n| n == 1), cols = [in0], rows = [in0],
                gemm_w = [none], tp = [whole];
            RouteExpertScale [SubOp::RouteExpertScale { .. }] arity = (|n| n == 3), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            // The MoE pair-row ops: their `[pairs]` cols class lays the rows out `[m, k·w]`, so the
            // registered row count is the token count and the pair structure is the target's to
            // derive. ExpertUnsort restores TOKEN order from pair rows.
            ExpertSort [SubOp::ExpertSort { .. }] arity = (|n| n == 2), cols = [pairs in0 k],
                rows = [m], gemm_w = [none], tp = [whole];
            ExpertMatmul [SubOp::ExpertMatmul { .. }] arity = (|n| n == 3 || n == 4), cols = [pairs n k],
                rows = [m], gemm_w = [in 2], tp = [whole];
            ExpertGatedAct [SubOp::ExpertGatedAct { .. }] arity = (|n| n == 2), cols = [in0],
                rows = [m], gemm_w = [none], tp = [whole];
            ExpertAct [SubOp::ExpertAct { .. }] arity = (|n| n == 1), cols = [in0],
                rows = [m], gemm_w = [none], tp = [whole];
            ExpertUnsort [SubOp::ExpertUnsort] arity = (|n| n == 2), cols = [in0], rows = [m],
                gemm_w = [none], tp = [whole];
            ExpertCombine [SubOp::ExpertCombine { .. }] arity = (|n| n == 2), cols = [field hidden],
                rows = [in0], gemm_w = [none], tp = [whole];
            // The whole block past its router's logits, one node (`MoeOperand`). Its bank's
            // tensors are the kernel's operands, staged by the kernel's own binding, never by a
            // per-op gemm retile; a target without that kernel expands it to the chain above.
            // The tape states its `MoeOperand::COUNT` operands first; a target whose kernel binds
            // more (its constant tables, its scratch) appends them after, at its own mint.
            Moe [SubOp::Moe { .. }] arity = (|n| n >= $crate::subtile_ir::MoeOperand::COUNT),
                cols = [bank experts hidden], rows = [in0], gemm_w = [none], tp = [experts];
            SampleRowsGather [SubOp::SampleRowsGather] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            SampleRowsScatter [SubOp::SampleRowsScatter] arity = (|n| n == 1), cols = [in0],
                rows = [in0], gemm_w = [none], tp = [whole];
            // `[rows, over, weight]`, or `[.., weight, w_scale]` for an fp8 matmul.
            AllRowsMatmul [SubOp::AllRowsMatmul] arity = (|n| n == 3 || n == 4), cols = [in1],
                rows = [in0], gemm_w = [in 2], tp = [whole];
        }
    };
}

// ── Derived: output width ───────────────────────────────────────────
// The arm's pattern and body come from one row's `cols` class; a field-reading class binds the
// row's own field name in the pattern, so no arm needs a nested match.
macro_rules! __out_cols_pat {
    ($kind:ident, $pat:pat, [field $f:ident]) => {
        $crate::subtile_ir::SubOp::$kind { $f, .. }
    };
    ($kind:ident, $pat:pat, [q_width_masked $a:ident $m:ident]) => {
        $crate::subtile_ir::SubOp::$kind { $a, $m, .. }
    };
    ($kind:ident, $pat:pat, [q_width_base $a:ident]) => {
        $crate::subtile_ir::SubOp::$kind { $a, .. }
    };
    ($kind:ident, $pat:pat, [nz $f:ident]) => {
        $crate::subtile_ir::SubOp::$kind { $f, .. }
    };
    ($kind:ident, $pat:pat, [pairs in0 $k:ident]) => {
        $crate::subtile_ir::SubOp::$kind { $k, .. }
    };
    ($kind:ident, $pat:pat, [pairs $f:ident $k:ident]) => {
        $crate::subtile_ir::SubOp::$kind { $f, $k, .. }
    };
    ($kind:ident, $pat:pat, [bank $f:ident $w:ident]) => {
        $crate::subtile_ir::SubOp::$kind { $f, .. }
    };
    ($kind:ident, $pat:pat, $cols:tt) => {
        $pat
    };
}
macro_rules! __out_cols_body {
    ($w:ident, $s:expr, [in0]) => {
        $w(0)
    };
    ($w:ident, $s:expr, [in1]) => {
        $w(1)
    };
    ($w:ident, $s:expr, [one]) => {
        1u32
    };
    ($w:ident, $s:expr, [stick]) => {
        crate::subtile_ir::SAMPLE_BLOCK
    };
    ($w:ident, $s:expr, [ustick]) => {
        $crate::subtile_ir::CHAIN_IDX_BLOCK
    };
    ($w:ident, $s:expr, [field $f:ident]) => {
        *$f
    };
    ($w:ident, $s:expr, [q_width_masked $a:ident $m:ident]) => {
        $a.class($m.class()).q_width()
    };
    ($w:ident, $s:expr, [q_width_base $a:ident]) => {
        $a.base().q_width()
    };
    ($w:ident, $s:expr, [nz $f:ident]) => {
        $f.get()
    };
    ($w:ident, $s:expr, [pairs in0 $k:ident]) => {
        $w(0) * $k.get()
    };
    ($w:ident, $s:expr, [pairs $f:ident $k:ident]) => {
        *$f * $k.get()
    };
    ($w:ident, $s:expr, [bank $f:ident $w2:ident]) => {
        $f.bank.$w2.len()
    };
}

// ── Derived: output width's extent ──────────────────────────────────
// The width's dim, by the same `cols` class: an operand's width is that operand's extent, a
// width the compiler or the target fixes is a literal, and a width the op carries is the dim its
// producer states beside it (`OpDesc::cols`).
macro_rules! __out_cols_extent_body {
    ($w:ident, $n:ident, $stated:ident, $name:expr, [in0]) => {
        $crate::extent::unstated($w(0), $stated, $name)
    };
    ($w:ident, $n:ident, $stated:ident, $name:expr, [in1]) => {
        $crate::extent::unstated($w(1), $stated, $name)
    };
    ($w:ident, $n:ident, $stated:ident, $name:expr, [one]) => {
        $crate::extent::unstated($crate::extent::Extent::lit($n), $stated, $name)
    };
    ($w:ident, $n:ident, $stated:ident, $name:expr, [stick]) => {
        $crate::extent::unstated($crate::extent::Extent::lit($n), $stated, $name)
    };
    ($w:ident, $n:ident, $stated:ident, $name:expr, [ustick]) => {
        $crate::extent::unstated($crate::extent::Extent::lit($n), $stated, $name)
    };
    ($w:ident, $n:ident, $stated:ident, $name:expr, $cols:tt) => {
        $crate::extent::stated($n, $stated, $name)
    };
}

// ── Derived: output rows ────────────────────────────────────────────
// The same shape of derivation as `out_cols`, over the `rows` class. The two classes:
// - `[in0]` — the op preserves its operand 0's row count (the row scale a per-head Reshape
//   view introduced is carried by the tensors and inherited through operand 0);
// - `[m]` — the op's output rows are the TOKEN count `m`;
// - `[scale f]` — Reshape's own `m · mult / div`, the one op the front end states a scale for.
// A field-reading class binds the row's own field name in the pattern.
macro_rules! __out_rows_pat {
    ($kind:ident, $pat:pat, [scale $f:ident]) => {
        $crate::subtile_ir::SubOp::$kind { $f, .. }
    };
    ($kind:ident, $pat:pat, $rows:tt) => {
        $pat
    };
}
macro_rules! __out_rows_body {
    ($w:ident, $m:ident, [in0]) => {
        $w(0)
    };
    ($w:ident, $m:ident, [m]) => {
        $m
    };
    ($w:ident, $m:ident, [scale $f:ident]) => {{
        let r = u64::from($m) * u64::from($f.mult());
        let d = u64::from($f.div());
        assert!(
            r % d == 0,
            "a reshape over [{} rows] with scale {:?} is not a whole row count — the \
             bridge only mints whole multiples",
            $m,
            $f
        );
        (r / d) as u32
    }};
}

macro_rules! __carries_cols_body {
    ([in0]) => {
        false
    };
    ([in1]) => {
        false
    };
    ([one]) => {
        false
    };
    ([stick]) => {
        false
    };
    ([ustick]) => {
        false
    };
    ($cols:tt) => {
        true
    };
}

macro_rules! __out_rows_extent_body {
    ($w:ident, $m:ident, $dims:ident, [in0]) => {
        $w(0)
    };
    ($w:ident, $m:ident, $dims:ident, [m]) => {
        $m
    };
    ($w:ident, $m:ident, $dims:ident, [scale $f:ident]) => {
        $dims.scaled($m, $f.mult(), $f.div())
    };
}

// ── Derived: the gemm-weight operand ───────────────────────────────
// One class pair: `[in k]` names operand k as the op's GEMM WEIGHT, `[none]` says it has none.
// The arm's pattern is the row's own `$pat` — no field of the op keys the fact.
macro_rules! __gemm_w_body {
    ([none]) => {
        None
    };
    ([in $i:literal]) => {
        Some($i)
    };
}

// ── Derived: the sharding rule ──────────────────────────────────────
// One class per row, naming a `TpRule` variant (see `crate::tensor_parallel`).
macro_rules! __tp_body {
    ([contract]) => {
        $crate::tensor_parallel::TpRule::Contract
    };
    ([linear]) => {
        $crate::tensor_parallel::TpRule::Linear
    };
    ([pointwise]) => {
        $crate::tensor_parallel::TpRule::Pointwise
    };
    ([encode]) => {
        $crate::tensor_parallel::TpRule::Encode
    };
    ([rowwise]) => {
        $crate::tensor_parallel::TpRule::Rowwise
    };
    ([heads]) => {
        $crate::tensor_parallel::TpRule::Heads
    };
    ([view]) => {
        $crate::tensor_parallel::TpRule::View
    };
    ([collective]) => {
        $crate::tensor_parallel::TpRule::Collective
    };
    ([experts]) => {
        $crate::tensor_parallel::TpRule::Experts
    };
    ([whole]) => {
        $crate::tensor_parallel::TpRule::Whole
    };
}

macro_rules! __derive_registry {
    ($( $kind:ident [$pat:pat] arity = (|$an:ident| $arity:expr), cols = $cols:tt,
        rows = $rows:tt, gemm_w = $gw:tt, tp = $tp:tt; )*
     @expansion $( $ek:ident [$ep:pat] arity = (|$ean:ident| $ea:expr), cols = $ec:tt,
        rows = $erc:tt, gemm_w = $egw:tt, tp = $etp:tt; )*) => {
        __derive_registry! {
            $( $kind [$pat] arity = (|$an| $arity), cols = $cols, rows = $rows, gemm_w = $gw,
                tp = $tp; )*
            $( $ek [$ep] arity = (|$ean| $ea), cols = $ec, rows = $erc, gemm_w = $egw,
                tp = $etp; )*
        }

        /// Every op an arch-level construct expands to, as ONE match pattern (use it with
        /// `SubOp` in scope): the arm a target that realizes none of them refuses them by.
        #[macro_export]
        macro_rules! expansion_ops {
            () => {
                $( $ep )|*
            };
        }
    };
    ($( $kind:ident [$pat:pat] arity = (|$an:ident| $arity:expr), cols = $cols:tt,
        rows = $rows:tt, gemm_w = $gw:tt, tp = $tp:tt; )*) => {
        /// An op without its fields: how a declared target table names an op. Derived from the
        /// registry, so no table keeps a parallel list.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum SubOpKind {
            $( $kind, )*
        }

        impl<F: $crate::subtile_ir::RopeForm, S: $crate::subtile_ir::OpStage>
            $crate::subtile_ir::SubOp<F, S>
        {
            /// The op's kind.
            pub fn kind(&self) -> SubOpKind {
                use $crate::subtile_ir::{EwKind, SubOp};
                match self {
                    $( $pat => SubOpKind::$kind, )*
                }
            }

            /// The op's registry name — for dumps and refusal messages, so no consumer
            /// hand-writes a parallel string table.
            pub fn name(&self) -> &'static str {
                use $crate::subtile_ir::{EwKind, SubOp};
                match self {
                    $( $pat => stringify!($kind), )*
                }
            }

            /// Whether `n_operands` is legal for the op — used by the IR validator.
            pub fn arity_ok(&self, n_operands: usize) -> bool {
                use $crate::subtile_ir::{EwKind, SubOp};
                match self {
                    $( $pat => { let $an = n_operands; $arity } )*
                }
            }

            /// The op's output column count. `operand_cols(k)` yields the width of operand
            /// `k`; a row declaring `[in0]`/`[in1]` calls it, the other classes never do.
            /// Taking a LOOKUP rather than just `in0_cols` is what lets this serve every
            /// consumer: GDN's width comes from operand 1. The two attention ops'
            /// `[q_width_masked]`/`[q_width_base]` classes read the class's own query
            /// width off the op's own attention facts, minted at the bridge.
            pub fn out_cols(&self, operand_cols: impl Fn(usize) -> u32) -> u32 {
                use $crate::subtile_ir::{EwKind, SubOp};
                match self {
                    $( __out_cols_pat!($kind, $pat, $cols) =>
                        __out_cols_body!(operand_cols, self, $cols), )*
                }
            }

            /// The op's output width with its dim: [`Self::out_cols`]' number, its dim by the
            /// row's `cols` class — operand `k`'s own extent for `[in k]`, a literal for a width
            /// the compiler fixes (`[one]`, the sticks), and the producer's `stated` dim for a
            /// width the op itself carries ([`Self::carries_cols`]).
            pub fn out_cols_extent(
                &self,
                operand_cols: impl Fn(usize) -> $crate::extent::Extent,
                stated: $crate::lower::ColsDim,
            ) -> $crate::extent::Extent {
                use $crate::subtile_ir::{EwKind, SubOp};
                let n = self.out_cols(|k| operand_cols(k).len());
                match self {
                    $( $pat => __out_cols_extent_body!(operand_cols, n, stated, self.name(), $cols), )*
                }
            }

            /// Whether the op carries its own output width (its `cols` class reads the op, not
            /// an operand or a compiler constant), so its producer states the width's dim.
            pub fn carries_cols(&self) -> bool {
                use $crate::subtile_ir::{EwKind, SubOp};
                match self {
                    $( $pat => __carries_cols_body!($cols), )*
                }
            }

            /// The op's output rows with their dim: [`Self::out_rows`]' number, operand 0's
            /// extent for `[in0]`, the token count's for `[m]`, and Reshape's scale of the token
            /// count for `[scale f]`, its dim interned into `dims`.
            pub fn out_rows_extent(
                &self,
                m: $crate::extent::Extent,
                operand_rows: impl Fn(usize) -> $crate::extent::Extent,
                dims: &mut $crate::extent::Dims,
            ) -> $crate::extent::Extent {
                use $crate::subtile_ir::{EwKind, SubOp};
                let n = self.out_rows(m.len(), |k| operand_rows(k).len());
                let e = match self {
                    $( __out_rows_pat!($kind, $pat, $rows) =>
                        __out_rows_extent_body!(operand_rows, m, dims, $rows), )*
                };
                debug_assert_eq!(e.len(), n, "{}: the rows' extent is their number", self.name());
                e
            }

            /// The op's output ROW count. `operand_rows(k)` yields the REGISTERED row count of
            /// operand `k` (the row scale a per-head view introduced, carried by the tensors);
            /// `m` is the token count. A row declaring `[in0]` calls the lookup, `[m]` never
            /// does, and Reshape's `[scale f]` reads its own payload — the one op the front
            /// end states a row scale for.
            pub fn out_rows(&self, m: u32, operand_rows: impl Fn(usize) -> u32) -> u32 {
                use $crate::subtile_ir::{EwKind, SubOp};
                match self {
                    $( __out_rows_pat!($kind, $pat, $rows) =>
                        __out_rows_body!(operand_rows, m, $rows), )*
                }
            }

            /// ⭐ THE OP'S GEMM-WEIGHT OPERAND POSITION — the operand a target must re-tile /
            /// stage as a WEIGHT BUFFER, when the op has one. This is the exhaustiveness
            /// authority for every "which weights does the device retile?" collection: a
            /// gemm kind the collector does not name is a weight staged by the WRONG law
            /// (the 26b router defect — `RouterLogits`' `[E,hidden]` projection excluded
            /// from the kernel-weight manifest, staged verbatim into a stick-tiled slot,
            /// `A @ perm(W)`, junk output), so collectors REFUSE an op that carries a gemm
            /// weight they do not handle rather than letting it pass silently. `None` is
            /// NOT "no weight at all": a norm's gain, a router bias, an attention sink and
            /// a GDN bundle are weight READERS that stage by their own paths — classifying
            /// them here would make those collectors refuse them. A new op that reads a
            /// gemm weight MUST answer this row (`gemm_w = [in k]`) or every gemm-weight
            /// collector refuses it at bake.
            pub fn gemm_weight_input(&self) -> Option<usize> {
                use $crate::subtile_ir::{EwKind, SubOp};
                match self {
                    $( $pat => __gemm_w_body!($gw), )*
                }
            }

            /// ⭐ THE OP'S SHARDING RULE — what `crate::tensor_parallel::shard` may do with its
            /// operands' placements. A fact about the OP, never about a model or a weight's
            /// name: every collective the analysis inserts follows from these rows and the
            /// dataflow alone.
            pub fn tp_rule(&self) -> $crate::tensor_parallel::TpRule {
                use $crate::subtile_ir::{EwKind, SubOp};
                match self {
                    $( $pat => __tp_body!($tp), )*
                }
            }
        }
    };
}
for_each_subop!(__derive_registry);
