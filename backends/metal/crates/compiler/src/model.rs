// SPDX-License-Identifier: Apache-2.0
//! METAL'S EMISSION OF ONE CANONICAL MODEL: its buckets, each bucket's baked tapes and arena, the
//! pool that plays them, and the forward entry points over it — beside the weights struct the
//! shared pipeline emits from the tape's accessor set.

use std::collections::{BTreeMap, HashMap, HashSet};

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use scratchy_forward_compiler_frontend::classified::{OpKind, Program, UnrollIndex, WeightId};
use scratchy_forward_compiler_macro::codegen::{
    BackboneLayout, DFLASH2_BLOCK_LANES, KvCacheLayers, backbone_layout, bound_marker,
    bounds_for_wp, bucket_static_ident, dim_type, fuf_reads_target_hidden, fuf_uses_rotary,
    last_non_splice_node, lent_weight_id, lent_weight_prefix,
};
use scratchy_forward_compiler_macro::fuf::TileId;
use scratchy_forward_compiler_macro::target::{ModelCx, ModelEmission};
use scratchy_forward_compiler_macro::weight_vocab::WeightAccessor;
use scratchy_forward_compiler_macro::workload::WorkloadPoint;
use syn::Ident;

/// ⭐ A MODEL'S ARENA TYPES, EACH DECLARED ONCE: every extent its buckets' tile outputs are, spelled
/// at a bucket's rows' parameters, as one marker (`E<n>`); every colour its buckets' colourings
/// make — a slot and the extents it hosts — as one colour type (`K<n>`); and every colouring as one
/// arena of them (`S<n>`). Buckets whose colourings agree share all three, at their own rows
/// (`S0<U8, U128>`, their numbers as `typenum` types).
#[derive(Default)]
struct ArenaTypes {
    /// Each extent's marker, by its spelling.
    extents: BTreeMap<String, String>,
    /// Each arena value's extent's marker: what the bake names a binding of it by.
    values: scratchy_subtile::handoff::ArenaExtents,
    extent_defs: Vec<TokenStream>,
    /// The extents that compute over a bucket's rows ([`computes_over_rows`]).
    computed_defs: Vec<TokenStream>,
    colours: BTreeMap<String, String>,
    colour_defs: Vec<TokenStream>,
    arenas: BTreeMap<Vec<String>, String>,
    arena_defs: Vec<TokenStream>,
}

impl ArenaTypes {
    /// The marker of extent `at` (spelled at the rows' parameters).
    /// `computed`: whether it computes over the rows ([`computes_over_rows`]).
    fn extent(&mut self, (at, computed): &(TokenStream, bool)) -> Ident {
        let n = self.extents.len();
        let defs = match computed {
            true => &mut self.computed_defs,
            false => &mut self.extent_defs,
        };
        let name = (self.extents.entry(at.to_string())).or_insert_with(|| {
            let name = format_ident!("E{n}");
            defs.push(quote!(#name = #at;));
            name.to_string()
        });
        format_ident!("{name}")
    }

    /// Note arena value `value`'s extent, `at`: its marker is the one a binding of it names.
    fn value(&mut self, value: scratchy_subtile::handoff::ArenaValue, at: &(TokenStream, bool)) {
        let marker = self.extent(at).to_string();
        self.values.insert(value, marker);
    }

    /// The colour type of slot `slot` hosting the extents `sized` (counted in its bytes) and
    /// `unsized_`.
    fn colour(&mut self, slot: u32, sized: &[Ident], unsized_: &[Ident]) -> Ident {
        let def = quote!(= #slot [#(#sized),*] [#(#unsized_),*]);
        let n = self.colours.len();
        let defs = &mut self.colour_defs;
        let name = (self.colours.entry(def.to_string())).or_insert_with(|| {
            let name = format_ident!("K{n}");
            defs.push(quote!(#name #def));
            name.to_string()
        });
        format_ident!("{name}")
    }

    /// The arena whose slot `k` is `colours[k]`.
    fn arena(&mut self, colours: &[Ident]) -> Ident {
        let n = self.arenas.len();
        let defs = &mut self.arena_defs;
        let key = colours.iter().map(Ident::to_string).collect();
        let name = (self.arenas.entry(key)).or_insert_with(|| {
            let name = format_ident!("S{n}");
            defs.push(quote!(#name [#(#colours),*]));
            name.to_string()
        });
        format_ident!("{name}")
    }

    /// The declarations, in the model's `__arena`.
    fn tokens(&self) -> TokenStream {
        let (extents, computed) = (&self.extent_defs, &self.computed_defs);
        let (colours, arenas) = (&self.colour_defs, &self.arena_defs);
        quote! {
            ::scratchy_target_metal::arena_extents! { <M, S> [#(#extents)*] [#(#computed)*] }
            ::scratchy_target_metal::arena_colours! { <M, S> #(#colours)* }
            ::scratchy_target_metal::arena_schemas! { <M, S> #(#arenas)* }
        }
    }
}

/// A model's row inputs, one `T` each: their bytes a row (`RowInputs<u64>`, zero for an input the
/// model reads none of), or what its forward writes into each (`RowInputs<TokenStream>`, an
/// `Option` of the input).
///
/// The bytes — non-zero exactly for each input a tape of the model binds — are the one fact both
/// renderings read: what `METAL_INPUT_SET` sizes ([`Self::layout_args`]) and which inputs the
/// forward writes ([`Self::forward_fields`]). A forward writes an input exactly when its set holds
/// room for it — a vision tower, with no multimodal splice, writes no splice rows — and a new
/// input names its bytes and its write in the one struct both read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowInputs<T> {
    /// A vision tower's 2D-RoPE angles: f32 `[vision_head_dim/2]`.
    vision_rope_freqs: T,
    /// A vision tower's patch rows: model-dtype `[vision_in_features]`.
    pixels: T,
    /// A vision tower's learned positional embedding: model-dtype `[vision_embed_dim]`.
    pos_embeds: T,
    /// An MTP head's target hidden rows: model-dtype `[target hidden]`.
    target_hidden: T,
    /// A body with the multimodal splice: its embeddings, bf16 `[hidden]`.
    mm_embeds: T,
    /// A body with the multimodal splice: its destination rows, one u32.
    mm_dst_rows: T,
    /// An MRoPE decoder's cos/sin rows: model-dtype `[rot_dim]`.
    mrope_cos_sin: T,
}

impl<T> RowInputs<T> {
    /// Each input, by its `ForwardInputs` field, in `InputSetLayout::of`'s order.
    fn named(self) -> [(&'static str, T); 7] {
        let Self {
            vision_rope_freqs,
            pixels,
            pos_embeds,
            target_hidden,
            mm_embeds,
            mm_dst_rows,
            mrope_cos_sin,
        } = self;
        [
            ("vision_rope_freqs", vision_rope_freqs),
            ("pixels", pixels),
            ("pos_embeds", pos_embeds),
            ("target_hidden", target_hidden),
            ("mm_embeds", mm_embeds),
            ("mm_dst_rows", mm_dst_rows),
            ("mrope_cos_sin", mrope_cos_sin),
        ]
    }
}

impl RowInputs<u64> {
    /// The bytes a row of each, as `InputSetLayout::of`'s row consts.
    fn layout_args(self) -> TokenStream {
        let bytes =
            (self.named().into_iter()).map(|(_, b)| proc_macro2::Literal::u64_unsuffixed(b));
        quote!(#(#bytes,)*)
    }

    /// The `ForwardInputs` fields of the inputs: `writes`' of each the set holds room for, `None`
    /// of each it holds none of.
    fn forward_fields(self, writes: RowInputs<TokenStream>) -> TokenStream {
        let fields =
            (self.named().into_iter().zip(writes.named())).map(|((name, bytes), (_, write))| {
                let name = format_ident!("{name}");
                match bytes {
                    0 => quote!(#name: ::core::option::Option::None,),
                    _ => quote!(#name: #write,),
                }
            });
        quote!(#(#fields)*)
    }
}

/// Whether an extent of `shape` computes over a bucket's rows: names `num_tokens` or `sk_bucket`
/// anywhere but as its rows themselves (`Act<M, D>`), so it is an extent only where its dims' laws
/// hold at the bucket's rows.
fn computes_over_rows(shape: &[scratchy_forward_compiler_frontend::dim::Dim]) -> bool {
    use scratchy_forward_compiler_frontend::dim::Dim;
    fn names_rows(dim: &Dim) -> bool {
        match dim {
            Dim::Bound(name) => name == "num_tokens" || name == "sk_bucket",
            Dim::Lit(_) => false,
            Dim::Mul(parts) | Dim::Add(parts) => parts.iter().any(names_rows),
            Dim::Div(n, d) | Dim::FloorDiv(n, d) | Dim::CeilDiv(n, d) | Dim::Min(n, d) => {
                names_rows(n) || names_rows(d)
            }
        }
    }
    match shape {
        [] => false,
        [d] => names_rows(d),
        [rows, rest @ ..] => {
            let plain_rows = matches!(rows, Dim::Bound(name) if name == "num_tokens");
            (!plain_rows && names_rows(rows)) || rest.iter().any(names_rows)
        }
    }
}

/// A tile output of `shape` as the arena extent a colour hosts, `Act<rows, columns>`: its first
/// dim its rows, the product of the rest its columns (a rank-1 value is one row). A bucket's own
/// bounds are the bucket's rows' types, `num_tokens` as `m` and `sk_bucket` as `sk` (a colour
/// type's parameters, or one bucket's numbers); any other is the model's `__dims`' marker
/// ([`ModelDims::declare_tile_bounds`]).
fn arena_extent(
    shape: &[scratchy_forward_compiler_frontend::dim::Dim],
    m: &TokenStream,
    sk: &TokenStream,
) -> Result<TokenStream, String> {
    use scratchy_forward_compiler_frontend::dim::Dim;
    let mut bound = |name: &str| -> Result<TokenStream, String> {
        match name {
            "num_tokens" => Ok(m.clone()),
            "sk_bucket" => Ok(sk.clone()),
            _ => {
                let marker = bound_marker(name);
                Ok(quote!(__dims::#marker))
            }
        }
    };
    let (rows, cols) = match shape {
        [] => (Dim::Lit(1), Dim::Lit(1)),
        [d] => (Dim::Lit(1), d.clone()),
        [r, c] => (r.clone(), c.clone()),
        [r, rest @ ..] => (r.clone(), Dim::Mul(rest.to_vec())),
    };
    let (rows, cols) = (dim_type(&rows, &mut bound)?, dim_type(&cols, &mut bound)?);
    // `Act` is in scope wherever an extent is spelled (`scratchy_tensors::typed::Act`).
    Ok(quote!(Act<#rows, #cols>))
}

/// The shape an arena value of `fuf` has: a tile output's, or — the one graph source a step
/// names in the arena, the embedded hidden — its `Embed` tile's.
fn arena_value_shape(
    fuf: &scratchy_forward_compiler_macro::fuf::Fuf,
    value: scratchy_subtile::handoff::ArenaValue,
) -> Result<&scratchy_forward_compiler_frontend::dim::Shape, String> {
    use scratchy_subtile::handoff::ArenaValue;
    let output = |tile: u32, out: u8| {
        let node = fuf.nodes.get(tile as usize);
        node.and_then(|n| n.outputs.get(out as usize))
            .ok_or_else(|| format!("arena value of tile {tile} output {out}, which has none"))
    };
    match value {
        ArenaValue::Tile { tile, out } => output(tile, out),
        ArenaValue::Source(_) => {
            let embed = |n: &&scratchy_forward_compiler_macro::fuf::FufNode| {
                n.op == scratchy_forward_compiler_frontend::classified::OpKind::Embed
            };
            let mut embeds = fuf.nodes.iter().filter(embed);
            match (embeds.next(), embeds.next()) {
                (Some(embed), None) => output(embed.id.0, 0),
                _ => Err("the embedded hidden is not one `Embed` tile's output".to_string()),
            }
        }
    }
}

/// The model's `METAL_OFF_TAPE` static: its argmax, grammar mask and sampler kernels baked for its
/// logits `width` and `dtype`, and — `head`, a multi-token-prediction head's drafts a step and the
/// width of the hidden rows its passes read — its chain between passes
/// (`scratchy_target_metal::off_tape`).
fn metal_off_tape_tokens(
    width: u64,
    mc: &scratchy_ir::model_facts::ModelFacts,
    head: Option<(u32, u32)>,
    vocab_suffix: Option<scratchy_target_metal::off_tape::VocabSuffix>,
) -> TokenStream {
    use scratchy_target_metal::off_tape::{
        ByCodes, Dflash2Role, EachKey, Key, OffTape, SamplerStages, SuffixKernels, Symbol as _,
        TabledKernel, TargetSampling, Uniform, VocabSuffix,
    };
    use scratchy_target_metal::tape::ids::{BlockSize, HiddenSize, LogitsWidth, NumDrafts, RotDim};
    use scratchy_target_metal::tape::kernel_constants::{DraftAcceptConstants, MtpChainConstants};
    let width = u32::try_from(width).expect("logits width fits u32");
    use scratchy_ir::model_facts::DEFAULT_KV_PAGE;
    // The chain advances the full-context group's slots (KV group 0), at the global class's page;
    // a model without attention has no page of its own, and takes the default one.
    let page = mc
        .attention()
        .map_or(DEFAULT_KV_PAGE, |a| a.global().page());
    let block_size = BlockSize(page.get());
    // A draft block: its anchor row and its drafts.
    let block_rows = 1 + mc.spec_drafts().map_or(0, |d| d.get());
    let head = head.map(|(drafts, hidden)| MtpChainConstants {
        hidden: HiddenSize(hidden),
        drafts: NumDrafts(drafts),
        // An MRoPE head reads a cos/sin row a token in place of its position, its rot window
        // wide. The kernel's ABI spells the 1-D positions' path as 0.
        rope: RotDim(
            (mc.attention())
                .filter(|a| a.mrope().is_some())
                .map_or(0, |a| a.base().rot_dim().get()),
        ),
    });
    let keys = OffTape::keys(
        LogitsWidth(width),
        mc.act_dtype(),
        block_size,
        head,
        mc.spec_drafts().is_some(),
        vocab_suffix,
        // A DFlash2 drafter (its block and the token its proposal rows embed), or a target one
        // drafts for (the rows a lane of its verify holds: the drafter's block).
        match (mc.drafter(), mc.capture_slots()) {
            (Some(drafter), _) => Dflash2Role::Drafter(DraftAcceptConstants {
                rows: block_rows,
                mask: drafter.mask_token().get(),
            }),
            (None, Some(_)) => Dflash2Role::Target { block_rows },
            (None, None) => Dflash2Role::None,
        },
    );
    // Each kernel made from its key's symbol, of the kind its key is: `Baked::new` takes a symbol
    // of the kind its field is of, so one of another kind fails the build. The bake's static gives
    // what no type states: the metallib and namespace it compiled the kernel in.
    struct Baked;
    impl EachKey for Baked {
        type Out = TokenStream;
        fn key<M: TabledKernel>(&mut self, key: Key<M>) -> TokenStream {
            let kernel = crate::static_tape::kernel_ref(&key.pipeline_key());
            let symbol: TokenStream =
                (key.symbol.path().parse()).expect("a kernel's symbol spells a Rust expression");
            quote!(::scratchy_target_metal::off_tape::Baked::new(
                #symbol,
                #kernel.metallib,
                #kernel.namespace,
            ))
        }
    }
    let ids = keys.map(&mut Baked);
    let OffTape {
        vocab,
        argmax,
        argmax_dual_write,
        logprobs,
        grammar_mask,
        sampler,
        sampler_telemetry,
        chain_advance,
        mtp_chain,
        select_rows,
        drafts,
        vocab_suffix,
        dflash2_accept,
        dflash2_sampling,
    } = ids;
    let dflash2_sampling = dflash2_sampling.map(|TargetSampling { mass, search, draw }| {
        quote!(::scratchy_target_metal::off_tape::TargetSampling {
            mass: #mass,
            search: #search,
            draw: #draw,
        })
    });
    let vocab_suffix = vocab_suffix.map(
        |SuffixKernels {
             suffix,
             qmv,
             argmax,
         }| {
            let VocabSuffix {
                prefix,
                rows,
                hidden,
                bits,
                group,
                scale,
                verify_rows,
                window,
            } = suffix;
            use scratchy_target_metal::tape::quantized::ScaleDtype;
            // Minted in a const context: a width or group no kernel is instantiated for fails the
            // build.
            let (bits, group) = (bits.get(), group.get());
            let scale = match scale {
                ScaleDtype::F16 => {
                    quote!(::scratchy_target_metal::tape::quantized::ScaleDtype::F16)
                }
                ScaleDtype::Bf16 => {
                    quote!(::scratchy_target_metal::tape::quantized::ScaleDtype::Bf16)
                }
            };
            let ByCodes {
                as_written,
                offset8,
            } = qmv;
            quote!(::scratchy_target_metal::off_tape::SuffixKernels {
                suffix: ::scratchy_target_metal::off_tape::VocabSuffix {
                    prefix: #prefix,
                    rows: #rows,
                    hidden: #hidden,
                    bits: const { ::scratchy_target_metal::tape::ids::PackedBits::of(#bits) },
                    group: const { ::scratchy_target_metal::tape::ids::PackedGroupSize::of(#group) },
                    scale: #scale,
                    verify_rows: #verify_rows,
                    window: #window,
                },
                qmv: ::scratchy_target_metal::off_tape::ByCodes {
                    as_written: &[#(#as_written),*],
                    offset8: &[#(#offset8),*],
                },
                argmax: #argmax,
            })
        },
    );
    let vocab = vocab.get();
    fn stages<Finalize: TabledKernel>(
        s: SamplerStages<Uniform<TokenStream>, Finalize>,
    ) -> TokenStream {
        let SamplerStages {
            softmax_reduce,
            softmax_materialize,
            descent: [round1, round2],
            count_compact,
            finalize,
        } = s;
        quote!(::scratchy_target_metal::off_tape::SamplerStages {
            softmax_reduce: #softmax_reduce,
            softmax_materialize: #softmax_materialize,
            descent: [#round1, #round2],
            count_compact: #count_compact,
            finalize: #finalize,
        })
    }
    let (sampler, sampler_telemetry) = (stages(sampler), stages(sampler_telemetry));
    let option = |k: Option<TokenStream>| match k {
        Some(k) => quote!(::core::option::Option::Some(#k)),
        None => quote!(::core::option::Option::None),
    };
    let (mtp_chain, vocab_suffix, dflash2_accept, dflash2_sampling) = (
        option(mtp_chain),
        option(vocab_suffix),
        option(dflash2_accept),
        option(dflash2_sampling),
    );
    quote! {
        /// This model's off-tape kernels, baked for its logits.
        #[cfg(scratchy_target = "metal")]
        pub static METAL_OFF_TAPE: ::scratchy_target_metal::off_tape::OffTapeKernels = {
            ::scratchy_target_metal::off_tape::OffTape {
                vocab: ::scratchy_target_metal::tape::ids::LogitsWidth(#vocab),
                argmax: #argmax,
                argmax_dual_write: #argmax_dual_write,
                logprobs: #logprobs,
                grammar_mask: #grammar_mask,
                sampler: #sampler,
                sampler_telemetry: #sampler_telemetry,
                chain_advance: #chain_advance,
                mtp_chain: #mtp_chain,
                select_rows: #select_rows,
                drafts: #drafts,
                vocab_suffix: #vocab_suffix,
                dflash2_accept: #dflash2_accept,
                dflash2_sampling: #dflash2_sampling,
            }
        };
    }
}

/// A multi-token-prediction head drafting over a prefix of its target's vocabulary — its logits
/// `vocab_size` wide, its target's `target_vocab_size` — whose lm_head is MLX-affine: the rest of
/// its target's lm_head (`scratchy_target_metal::off_tape::VocabSuffix`), at the widths its
/// lm_head is quantized to, a pass reading at most its `spec_verify_rows` rows. `None` for any
/// other model; a head whose lm_head is stored otherwise (a dense bf16 build) has no kernel past
/// its prefix, and drafts over the prefix alone.
fn metal_vocab_suffix(
    program: &Program,
    fuf: &scratchy_forward_compiler_macro::fuf::Fuf,
    model: &scratchy_forward_compiler_macro::config::ModelParams,
    mc: &scratchy_ir::model_facts::ModelFacts,
) -> Option<scratchy_target_metal::off_tape::VocabSuffix> {
    let (&prefix, &all) = (
        model.bounds.get("vocab_size")?,
        model.bounds.get("target_vocab_size")?,
    );
    if all <= prefix {
        return None;
    }
    let stem = &model.source_stem;
    let bound = |name: &str| {
        *(model.bounds.get(name)).unwrap_or_else(|| {
            panic!("`{stem}`: a head drafting over a vocabulary prefix declares its `{name}`")
        })
    };
    let (verify_rows, window) = (bound("spec_verify_rows"), bound("spec_wide_window"));
    let lm_head = lent_weight_prefix(
        program,
        fuf,
        model,
        scratchy_forward_compiler::LentWeight::LmHead,
    )?;
    let qc = model.quantization.as_ref()?;
    let codes = affine_codes_of(
        scratchy_forward_compiler_macro::quantization::role_storage_in(
            program, qc, &lm_head, None,
        )?,
    )?;
    let fits = |v: u64| u32::try_from(v).expect("a vocabulary fits u32");
    Some(scratchy_target_metal::off_tape::VocabSuffix {
        prefix: fits(prefix),
        rows: fits(all - prefix),
        hidden: fits(mc.hidden().get() as u64),
        bits: codes.bits(),
        group: codes.group(),
        scale: mc.scale_dtype(),
        verify_rows: fits(verify_rows),
        window: fits(window),
    })
}

/// The codes Metal's affine family reads a weight held at `storage` as, where the macro keeps
/// its codes packed on device (unsigned codes, scaled and offset per group); `None` for a weight
/// it holds dense or dequantizes at load.
fn affine_codes_of(
    storage: &scratchy_forward_compiler_macro::quantization::Storage,
) -> Option<scratchy_target_metal::tape::codes::Codes> {
    storage.affine()?;
    let codes =
        scratchy_target_metal::tape::codes::CodesFormat::Affine.instantiate(&storage.scheme());
    Some(codes.unwrap_or_else(|| {
        panic!(
            "storage `{}` keeps its codes packed at a width or group no affine kernel is \
             instantiated for: {:?}",
            storage.name,
            storage.scheme(),
        )
    }))
}

/// One canonical model's emission on metal.
pub(crate) fn emit(cx: &ModelCx<'_>) -> ModelEmission {
    let ModelCx {
        program,
        model,
        fuf,
        workloads,
        inferred,
        tp_world_size,
        ..
    } = *cx;
    let model_facts = *cx.facts;
    // A head reading its target's KV (`reads_target_kv`) binds its target's int8 store.
    let reads_target_kv = model.arch.reads_target_kv;
    let emit_struct = cx.struct_with;
    let model_dims = cx.dims_of;
    // The struct before the tape's accessors: what a canonical whose lowering refuses keeps.
    let (weights, weights_packed_rows) = cx.struct_of(None);
    let mut tape_accessors_for_struct: Option<Vec<WeightAccessor>> = None;
    // The config params and the typed facts are ONE model — the bridge takes them together.
    let bridge_model = scratchy_forward_compiler_macro::to_wavefront::BridgeModel {
        params: model,
        facts: &model_facts,
    };

    // Group workload points by TAPE fingerprint. Buckets that lower to
    // the same tape produce byte-identical fn bodies, so the canonical
    // is lowered ONCE and duplicates delegate to it through the bucket
    // table. Public API (every `forward_m_<M>[_sk_<SK>]` /
    // `forward_backbone_m_<M>[_sk_<SK>]` name a user might take a
    // fn-pointer to) is preserved. Dedup runs over `(num_tokens,
    // sk_bucket)` 2-D points.
    let bucket_points: Vec<WorkloadPoint> = workloads.iter().copied().collect();
    let bucket_canonical: Vec<WorkloadPoint> = {
        let mut tape_to_canonical: HashMap<String, WorkloadPoint> = HashMap::new();
        let mut bucket_canonical = Vec::with_capacity(bucket_points.len());
        for wp in &bucket_points {
            let bounds = bounds_for_wp(model, *wp, tp_world_size);
            let fp = match scratchy_forward_compiler_macro::to_wavefront::lower_decode_to_wavefront(
                fuf,
                inferred,
                &bounds,
                &bridge_model,
                scratchy_forward_compiler_macro::to_wavefront::KvPool::at_context(
                    scratchy_forward_compiler_macro::to_wavefront::PrefixCapacity::new(
                        std::num::NonZeroU32::new(8192).unwrap(),
                    ),
                ),
                wp.num_tokens as u32,
                scratchy_forward_compiler_macro::to_wavefront::ExpertBanks::Rows(
                    &scratchy_target_metal::tape::typed::EXPERT_KERNEL_ROWS,
                ),
            ) {
                Ok(l) => {
                    let m = wp.num_tokens as u32;
                    // A canonical realizes its codec guards at its own rows
                    // (`metal_guard_gates`), for every bucket it stands for: buckets whose
                    // realizations differ cannot share one (`lower_canonical` refuses it).
                    let guards = scratchy_target_metal::op_abi::metal_guard_gates(m);
                    let ops = l
                        .input
                        .ops
                        .iter()
                        .map(|od| {
                            // Row counts that track the bucket's `m`
                            // normalize to their EMISSION CLASS (decode
                            // m=1 vs prefill m>1 select different
                            // attention forms); fixed row counts stay
                            // verbatim. Normalizing to one sentinel
                            // collapsed m=1 with m=2 — the drift gate
                            // caught it against the solve's folding.
                            // The metal fold pass folds matvec ends on
                            // every bucket in the qmv matvec band (its
                            // floor: `QMV_MATVEC_BAND_ROWS`) and not
                            // above, so the classes split there too —
                            // a shared canonical would bake one band's
                            // steps at the other's bucket.
                            let band = scratchy_target_metal::tape::quantized::QMV_MATVEC_BAND_ROWS;
                            let mm = if od.m.len() == m {
                                if m == 1 {
                                    u32::MAX
                                } else if m <= band {
                                    u32::MAX - 1
                                } else {
                                    // An MLA attention un-absorbs its own rows only over
                                    // enough of them to pay (the geometry's law, which the
                                    // fold reads at the canonical's rows): those buckets are a
                                    // class of their own.
                                    let unabsorbs = matches!(
                                        od.op,
                                        scratchy_subtile::subtile_ir::SubOp::MlaAttend { mla, .. }
                                            if mla.unabsorbing_pays(m)
                                    );
                                    u32::MAX - 2 - u32::from(unabsorbs)
                                }
                            } else {
                                od.m.len()
                            };
                            format!("{:?}#{mm}#{:?};", od.op, od.inputs)
                        })
                        .collect::<String>();
                    format!("{guards:?}{ops}")
                }
                Err(e) => format!("REFUSED:{e:?}"),
            };
            bucket_canonical.push(*tape_to_canonical.entry(fp).or_insert(*wp));
        }
        bucket_canonical
    };

    // Lower every canonical tape_index once, backbone-shaped: skip the
    // terminal subgraph (the `gemm(<final_norm>, lm_head)` row) and
    // emit it separately as a tiny LM_HEAD slice. forward and
    // forward_backbone share the backbone slice; forward additionally
    // runs LM_HEAD; forward_backbone DtoD-copies the backbone-output
    // slot. No more pair of near-identical full slices per tape_index.
    let mut canonical_lowered: BTreeMap<
        WorkloadPoint,
        (
            /* num_slots */ u32,
            /* backbone_slot */ u32,
            /* terminal_slot */ u32,
            /* slots: shared coloring across every tape_index in this
             * canonical's group. Per-tape_index arena_bytes (below in
             * the metal emission loop) computes its OWN sizes from
             * this map + that tape_index's bounds, so each tape_index gets
             * a tight arena sized for its own num_tokens. */
            scratchy_forward_compiler_macro::weight_vocab::SlotMap,
        ),
    > = BTreeMap::new();
    // `last_node_id` must be the lm_head Gemm, not one of the post-Embed `MmEmbedSplice` nodes
    // that sit at fuf-array-tail but semantically belong near the Embed; walking past them with
    // `last_non_splice_node` recovers the real terminal. The metal bucket facts walk the logits
    // chain from it (#784).
    let last_node_id = last_non_splice_node(fuf)
        .expect("non-empty FUF expected")
        .id;
    let layout = backbone_layout(fuf, program);
    // The canonical tuple starts as an empty placeholder and the
    // front-end swap below fills every field from the shared tape (a
    // swap that then refuses panics loudly there — an empty stream
    // cannot ship silently because the bucket table still reads these
    // fields).
    for (i, wp) in bucket_points.iter().enumerate() {
        if bucket_canonical[i] != *wp {
            continue;
        }
        canonical_lowered.insert(
            *wp,
            (
                0,
                0,
                0,
                scratchy_forward_compiler_macro::weight_vocab::SlotMap::new(),
            ),
        );
    }

    // `sk_axis_active`: true when the model declared `sk_buckets`;
    // otherwise every wp has sk_bucket==0 and the table emits
    // `[0, u64::MAX)` for sk on every entry.
    let sk_axis_active = workloads.iter().any(|wp| wp.sk_bucket != 0);
    let num_tokens_points: Vec<u64> = workloads.num_tokens_points();
    let mut sk_by_m: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for wp in workloads.iter() {
        sk_by_m.entry(wp.num_tokens).or_default().push(wp.sk_bucket);
    }
    for v in sk_by_m.values_mut() {
        v.sort();
        v.dedup();
    }

    // (m_min, m_max_excl, sk_min, sk_max_excl) for each workload.
    // M=1 is special-cased: the solver may pick M=1-only kernels
    // (cutlass_gemv) that fail at M>1, so the next tape_index starts at
    // M=2 even if the configured points list `[1, 8, ...]`.
    let m_max_excl_for = |m_idx: usize| -> u64 {
        if m_idx + 1 == num_tokens_points.len() {
            u64::MAX
        } else {
            num_tokens_points[m_idx + 1]
        }
    };
    let m_min_for = |m_idx: usize, m: u64| -> u64 {
        if m_idx > 0 && num_tokens_points[0] == 1 && num_tokens_points[m_idx - 1] == 1 {
            2
        } else {
            m
        }
    };
    let m_idx_of: HashMap<u64, usize> = num_tokens_points
        .iter()
        .enumerate()
        .map(|(i, &m)| (m, i))
        .collect();

    // THE METAL FRONT END. Each decode canonical is lowered from the SHARED subtile tape by
    // `crate::canonical::lower_canonical` — metal's orchestration lives in
    // the target's compiler crate. This computes the facts only the macro can (the weight table's
    // paths, the embed's storage, the MLP form, the per-module MoE widths), makes the one call, and
    // writes back what the bucket table, the arena statics, the accessor table and the bake read.
    let mut metal_steps: BTreeMap<WorkloadPoint, crate::canonical::ClassedCanonical> =
        BTreeMap::new();
    // THE MODEL'S SOURCE MANIFEST: every weight family its tapes bind, interned as the canonicals
    // lower, plus the class rotary tables rope-on-read binds (the same caches the Weights struct
    // declares: `rotary`, and `rotary_local` on a dual-rotary arch).
    let mut metal_sources = crate::canonical::SourceManifest::default();
    let metal_rotary = fuf_uses_rotary(fuf).then(|| {
        let local = fuf.nodes.iter().any(|n| {
            n.inputs.iter().any(|i| {
                matches!(
                    i,
                    scratchy_forward_compiler_macro::fuf::FufInput::Extern {
                        kind:
                            scratchy_forward_compiler_frontend::classified::ExternKind::RotaryLocal,
                        ..
                    }
                )
            })
        });
        metal_sources.rotary_tables(local)
    });
    // The head weight the model's logits read — the one statement of which weight the head is
    // (`codegen::head_weight`, the terminal walk `backbone_layout` classifies by): the weight a
    // drafter borrows of its target (`LentWeight::LmHead`) and a tied head shares with the
    // embedding table, so its family's codes vote the way every reader of it reads them
    // (`MetalStepFacts::head_weight` → `MetalStepTape::as_stored_sources`).
    let head_weight = scratchy_forward_compiler_macro::codegen::head_weight(fuf, program);
    // The field each weight a head borrows of its target is held at, on this model: what a head
    // is lent and a target lends ([`crate::canonical::Lent`]).
    let mut lent_fields: Option<Vec<(scratchy_forward_compiler::LentWeight, String)>> = None;
    for (canonical, (ns_field, bb_slot_field, term_field, slots_dec)) in
        canonical_lowered.iter_mut()
    {
        use crate::canonical as mc3;
        use scratchy_forward_compiler_macro::weight_bindings::{MlpPacking, WeightAbi};
        use scratchy_target_metal::tape::step as st;
        let (m, stem) = (canonical.num_tokens, &model.source_stem);
        let bounds = bounds_for_wp(model, *canonical, tp_world_size);
        let prefix = scratchy_forward_compiler_macro::to_wavefront::KvPool::at_context(
            scratchy_forward_compiler_macro::to_wavefront::PrefixCapacity::new(
                std::num::NonZeroU32::new(8192).unwrap(),
            ),
        );
        let l = match scratchy_forward_compiler_macro::to_wavefront::lower_decode_to_wavefront(
            fuf,
            inferred,
            &bounds,
            &bridge_model,
            prefix,
            m as u32,
            scratchy_forward_compiler_macro::to_wavefront::ExpertBanks::Rows(
                &scratchy_target_metal::tape::typed::EXPERT_KERNEL_ROWS,
            ),
        ) {
            Ok(l) => l,
            // METAL HAS NO KERNEL (dense MoE) is not a front-end gap: the canonical gets no steps,
            // so the bake bakes NO variants and the pool refuses at load. Anything else has no
            // fallback.
            Err(e) => {
                assert!(
                    e.is_no_kernel(),
                    "[m2-flip] {stem} m={m}: the shared tape refused a DECLARED pilot ({e:?}) — \
                     with the solve off there is no fallback",
                );
                eprintln!("[m2-eq] {stem} m={m} wavefront REFUSED: {e}");
                continue;
            }
        };
        // A preset's widths are the kernels' (`quantization`'s preset check refuses any other),
        // so each mints.
        let affine_bits = |b: u32| {
            st::PackedBits::new(b).unwrap_or_else(|| {
                panic!("an affine width of {b} bits, which no kernel is instantiated for")
            })
        };
        let embed_quant = fuf.nodes.iter().find_map(|n| {
            match (
                n.op,
                scratchy_forward_compiler_macro::weight_vocab::weight_storage_of(n),
            ) {
                (OpKind::Embed, Some(storage)) => {
                    affine_codes_of(storage).map(|codes| (codes.group(), codes.bits()))
                }
                _ => None,
            }
        });
        let fused_mlp = l.input.ops.iter().all(|od| match od.op {
            scratchy_subtile::subtile_ir::SubOp::MatmulTile { weight, .. } => {
                !scratchy_target_metal::tape::typed::AFFINE_ROW.accepts(weight.scheme())
            }
            _ => true,
        });
        // The fields the weights' layers are held in: one value, which the step records' sites
        // and the weights struct below both read.
        let families = scratchy_forward_compiler_macro::weight_bindings::Families::of(&l, program);
        lent_fields.get_or_insert_with(|| {
            (scratchy_forward_compiler::LentWeight::ALL.into_iter())
                .filter_map(|w| {
                    let id = lent_weight_id(program, fuf, model, w)?;
                    Some((w, families.base(id.0, None)))
                })
                .collect()
        });
        let embed_base = (program.weights.ids())
            .map(|id| families.base(id.0, None))
            .find(|p| p.contains("embed"));
        let embed_base = embed_base.unwrap_or_else(|| "embed_tokens".into());
        // Each DSL weight whose own subtree declares a `shared_expert`, by id: the bank a MoE op
        // reads is looked up by the weight it reads.
        let shared_expert_banks: std::collections::BTreeSet<u32> = (program.weights.ids())
            .filter(|&id| {
                let path = program.weights.path(id);
                let prefix: Vec<&str> = (path.iter().map(String::as_str))
                    .chain(["shared_expert"])
                    .collect();
                program.weights.has_subtree(&prefix)
            })
            .map(|id| id.0)
            .collect();
        let quant = model.quantization.as_ref();
        // A bank's widths, by the weight its op reads: its DSL path is the resolver's prefix.
        let widths = |bank: u32, layer: st::LayerId, body| {
            let qc = quant.expect("MoE widths are read for a quantized model only");
            let at = Some(UnrollIndex(layer.0 as u64));
            let prefix = program.weights.path(WeightId(bank)).join(".");
            let banks = scratchy_forward_compiler_macro::quantization::moe_expert_storages(
                program, qc, &prefix, at, body,
            );
            banks
                .projections()
                .map(|p| p.map(|storage| affine_bits(storage.packing().0)))
        };
        let facts = mc3::MetalStepFacts {
            families: &families,
            shared_expert_banks: &shared_expert_banks,
            embed_base: &embed_base,
            embed_quant,
            head_weight,
            mlp: if fused_mlp {
                mc3::MlpForm::Packed
            } else {
                mc3::MlpForm::Split
            },
            moe_expert_bits: quant.map(|_| &widths as &mc3::MoeExpertBits<'_>),
        };
        let mc = &model_facts;
        let buckets: Vec<u64> = (bucket_points.iter().zip(&bucket_canonical))
            .filter(|&(_, c)| c == canonical)
            .map(|(wp, _)| wp.num_tokens)
            .collect();
        let at = mc3::CanonicalAt {
            stem,
            m,
            buckets: &buckets,
            rows: match layout {
                BackboneLayout::Decoder => scratchy_subtile::sample_rows::ResultRows::Sampled,
                BackboneLayout::Encoder => scratchy_subtile::sample_rows::ResultRows::Every,
            },
        };
        let lowered = mc3::lower_canonical_classed(&l, &facts, mc, at, &mut metal_sources)
            .unwrap_or_else(|e| panic!("[m2-flip] {stem} m={m}: {e}"));
        // The narrow band's shared bucket facts — the classed lowering proved the wide band
        // keeps every one of them (only the step tapes may differ).
        *ns_field = lowered.narrow.colours.get();
        *bb_slot_field = lowered.narrow.hidden.0;
        *term_field = lowered.narrow.result.index();
        // Arena sizing evaluates a FUF shape per colour, so colour 0 (the embedded hidden) is
        // keyed by the FUF Embed tile.
        let mut arena = lowered.narrow.arena.clone();
        if let Some(et) = fuf.nodes.iter().find(|nd| nd.op == OpKind::Embed) {
            arena.insert_at(et.id, 0, 0);
        }
        *slots_dec = arena;
        metal_steps.insert(*canonical, lowered);
        // THE WEIGHTS STRUCT, from the tape's bindings. Metal's one ABI fact in it: a gate/up
        // pair is ONE packed `__fused__` buffer.
        let abi = WeightAbi {
            mlp: if fused_mlp {
                MlpPacking::Packed
            } else {
                MlpPacking::Split
            },
        };
        let synth = scratchy_forward_compiler_macro::weight_bindings::from_tape(
            &l, program, &families, abi,
        )
        .unwrap_or_else(|e| panic!("[weight-bindings] {stem}: {e}"));
        tape_accessors_for_struct = Some(synth.accessors);
    }
    let dims = model_dims(tape_accessors_for_struct.as_deref());
    let resolver = metal_sources.resolver(&|base| {
        dims.handle(base).map(|h| {
            let weights = &h.weights;
            (h.ty.clone(), quote!(__weights::#weights))
        })
    });
    let resolver_tokens = &resolver.tokens;
    // The Weights struct is emitted from the TAPE's accessor set.
    // Re-emitted HERE because the tape accessors only exist after the
    // front-end swap has lowered the canonical.
    let (weights, weights_packed_rows) = match tape_accessors_for_struct.as_ref() {
        Some(tape_accs) => emit_struct(Some(tape_accs), &dims),
        None => (weights, weights_packed_rows),
    };

    let mut bucket_table_entries: Vec<TokenStream> = Vec::new();
    for wp in &bucket_points {
        let m_idx = m_idx_of[&wp.num_tokens];
        let m_min = if wp.num_tokens == 1 {
            1
        } else {
            m_min_for(m_idx, wp.num_tokens)
        };
        let m_max_excl = if wp.num_tokens == 1 {
            2
        } else {
            m_max_excl_for(m_idx)
        };
        let (sk_min, sk_max_excl) = if sk_axis_active {
            let sk_buckets = &sk_by_m[&wp.num_tokens];
            let j = sk_buckets
                .iter()
                .position(|&sk| sk == wp.sk_bucket)
                .unwrap();
            // The first sk tape_index per m group must accept sk < its
            // own configured value — old codegen routed this via a
            // `_ =>` fallback arm onto the smallest sk fn. So emit
            // sk_min=0 for j==0 instead of wp.sk_bucket; without
            // this, find_bucket misses on small max_seqlen_k (the
            // prefill case for short prompts) and the fallback to
            // table[0] silently picks an m=1 row.
            let sk_min = if j == 0 { 0 } else { wp.sk_bucket };
            let sk_max_excl = if j + 1 == sk_buckets.len() {
                u64::MAX
            } else {
                sk_buckets[j + 1]
            };
            (sk_min, sk_max_excl)
        } else {
            (0u64, u64::MAX)
        };
        let m_min_lit = proc_macro2::Literal::u64_unsuffixed(m_min);
        let m_max_lit = if m_max_excl == u64::MAX {
            quote! { u64::MAX }
        } else {
            let v = proc_macro2::Literal::u64_unsuffixed(m_max_excl);
            quote! { #v }
        };
        let sk_min_lit = proc_macro2::Literal::u64_unsuffixed(sk_min);
        let sk_max_lit = if sk_max_excl == u64::MAX {
            quote! { u64::MAX }
        } else {
            let v = proc_macro2::Literal::u64_unsuffixed(sk_max_excl);
            quote! { #v }
        };
        bucket_table_entries.push(quote! {
            __B { m_min: #m_min_lit, m_max_excl: #m_max_lit, sk_min: #sk_min_lit, sk_max_excl: #sk_max_lit },
        });
    }

    // FORWARD_TABLE — one row per bucket: the `num_tokens` and `seqlen_k` bounds it serves, which
    // `scr model info`'s per-variant `dump()` prints.
    let forward_table = quote! {
        #[cfg(scratchy_target = "metal")]
        static FORWARD_TABLE: &[::scratchy_forward_compiler::BucketDump] = {
            use ::scratchy_forward_compiler::BucketDump as __B;
            &[
                #(#bucket_table_entries)*
            ]
        };
    };

    // METAL_BUCKETS — one row per distinct `num_tokens` point per routed fold band: the bands
    // colour differently, so each carries its own slots, terminal and arena (twin rows, sharing
    // everything, when the bands fold the same step tape). The
    // metal pool dispatches on `num_tokens` only (no sk axis); for
    // models that declared `sk_buckets` we pick the `sk_bucket == 0`
    // canonical at each `m`, falling back to whichever wp exists for
    // that `m` if the model elided the sk=0 entry. TinyLlama-class
    // models have no sk axis, so this is a 1:1 enumeration of
    // `num_tokens_points`.
    let mut metal_bucket_entries: Vec<TokenStream> = Vec::new();
    // Each row of `METAL_BUCKETS` as its bucket type, in row order: its rows, band and arena
    // (`baked_buckets!`).
    let mut metal_bucket_types: Vec<TokenStream> = Vec::new();
    let mut metal_arena_bytes_statics: Vec<TokenStream> = Vec::new();
    let mut metal_tape_cmds = crate::static_tape::CommandPool::default();
    // The most arena slots a bucket has: how many the model's arena ranks rank (`RankedSlots`).
    let mut metal_arena_slots: u32 = 0;
    // Every colour and arena the buckets' colourings make, in the model's `__arena`.
    let mut metal_arena_types = ArenaTypes::default();
    // Whether the model's tapes read a paged KV pool. One that reads none (Splash's DFlash2
    // drafter, whose rings are its KV) holds any pool's block count at its ladder's floor.
    let pool_block_cap = match KvCacheLayers::of(fuf).any() {
        true => quote! { ctx.kv_cache.max_blocks_per_seq },
        false => quote! { 0 },
    };
    // The KV cap rungs every bucket bakes, topped by every block the model's positions fill.
    let metal_cap_ladder = {
        use scratchy_target_metal::tape::ids::{BlockSize, MaxPositions};
        let mc = &model_facts;
        let max_pos = KvCacheLayers::of(fuf).any().then(|| {
            let max_pos = model.bounds.get("max_position_embeddings").copied();
            max_pos
                .and_then(|p| u32::try_from(p).ok())
                .map(MaxPositions)
                .unwrap_or_else(|| {
                    panic!(
                        "model `{}`: no u32 max_position_embeddings to top the KV cap ladder",
                        model.source_stem
                    )
                })
        });
        // The pool's page is the base class's; a model without attention reads no pool (its
        // `max_pos` is `None`), and its ladder is the floor whatever the page.
        let page = mc
            .attention()
            .map_or(scratchy_ir::model_facts::DEFAULT_KV_PAGE, |a| {
                a.base().page()
            });
        let ladder = crate::static_tape::kv_cap_ladder(max_pos, BlockSize(page.get()));
        eprintln!(
            "[metal bake] {}: KV cap rungs {ladder:?}",
            model.source_stem
        );
        ladder
    };
    // Splash's two draft graphs (runtime/model/DFlashDraft.cpp `addContextCommit`, `addDecode`)
    // are one tape here, played apart. A DFlash2 drafter's block draft runs a step's lanes'
    // blocks: at most its target's verify rows (`spec_verify_rows`), so at the smallest bucket
    // that holds them (`plays_result_through`). A bucket past it plays the context commit alone,
    // and its arena holds what the commit's tiles (`commit_tiles`) write: the block's — its
    // lm_head's logits, a vocabulary a row, above all — are never written there.
    // The rows are a lane's (`spec_verify_rows`) times the lanes a step drafts
    // (`scratchy_serving_engine::spec_decode::BLOCK_LANES`, Splash's SPLASH_MAXIMUM_BATCH_WIDTH).
    let plays_result_through = match model.bounds.get("selector_rank") {
        Some(&rank) if rank > 0 => {
            (model.bounds.get("spec_verify_rows").copied()).and_then(|rows| {
                let rows = rows * DFLASH2_BLOCK_LANES;
                num_tokens_points
                    .iter()
                    .copied()
                    .filter(|&m| m >= rows)
                    .min()
            })
        }
        _ => None,
    };
    let commit_tiles: HashSet<TileId> = {
        let mut live: HashSet<TileId> = HashSet::new();
        let mut todo: Vec<TileId> = (fuf.nodes.iter())
            .filter(|n| {
                n.op == scratchy_forward_compiler_frontend::classified::OpKind::DraftContextKv
            })
            .map(|n| n.id)
            .collect();
        while let Some(id) = todo.pop() {
            if live.insert(id) {
                todo.extend(fuf.get(id).inputs.iter().filter_map(|i| match *i {
                    scratchy_forward_compiler_macro::fuf::FufInput::Tile { id, .. } => Some(id),
                    _ => None,
                }));
            }
        }
        live
    };
    for &m in &num_tokens_points {
        // Prefer the sk=0 canonical for this `m`; fall back to any wp
        // at `m` if the model never declared sk=0 explicitly.
        let wp = bucket_points
            .iter()
            .find(|wp| wp.num_tokens == m && wp.sk_bucket == 0)
            .copied()
            .or_else(|| bucket_points.iter().find(|wp| wp.num_tokens == m).copied())
            .expect("every num_tokens point has at least one wp");
        let i = bucket_points
            .iter()
            .position(|w| *w == wp)
            .expect("wp came from bucket_points");
        let canonical = bucket_canonical[i];
        let (num_slots_b, backbone_slot_b, terminal_slot_b, slots_b) =
            &canonical_lowered[&canonical];
        let bucket_m_lit = proc_macro2::Literal::u32_unsuffixed(m as u32);

        // Per-tape_index arena_bytes: register-coloring tells us which
        // (tile, output_slot) pairs share an arena slot; for THIS
        // tape_index M we evaluate each tile's output shape against this
        // tape_index's bounds and take the per-color max. Each tape_index
        // gets a tight arena sized exactly for its own num_tokens —
        // the worker pool elementwise-maxes across MetalBucketSpec
        // entries once at init time to size the per-worker arena
        // (init-time alloc, reused across every forward).
        let bp_bounds = bounds_for_wp(model, wp, tp_world_size);
        let plays_result = plays_result_through.is_none_or(|through| m <= through);
        // One fold band's bucket facts — its colouring's slot count, terminal, hidden and
        // per-slot bytes; each band's step tape was coloured under its own colouring, so its
        // bucket row carries its own. The logits: the terminal tile and the in-place logit
        // tail under it, back to the lm_head — the terminal slot's chain. A forward leaves only
        // the rows its step samples there, so they take that slot's bytes a row
        // (`MetalBucketSpec::logits_row_bytes`), its rows counted at load; an encoder's
        // terminal rows are every row, as are every row of a backend that samples none (metal
        // alone compacts them). A tile output the coloring did not register (a refused
        // canonical's empty map, an input the tape's arena keys by another tile) is in no
        // slot, so not the terminal's.
        let mut band_facts = |num_slots: u32,
                              terminal_slot: u32,
                              backbone_slot: u32,
                              slots: &scratchy_forward_compiler_macro::weight_vocab::SlotMap|
         -> (u32, u32, u32, u64, (Ident, Vec<String>)) {
            let in_terminal = |id: TileId, slot: u8| {
                (slots.iter()).any(|(at, colour)| at == (id, slot) && colour == terminal_slot)
            };
            let logits_tiles: Vec<(TileId, u8)> = match layout {
                BackboneLayout::Decoder => {
                    let mut chain = vec![(last_node_id, 0u8)];
                    while let Some(&(tile, _)) = chain.last() {
                        let under = fuf.get(tile).inputs.iter().find_map(|i| match *i {
                            scratchy_forward_compiler_macro::fuf::FufInput::Tile { id, slot }
                                if in_terminal(id, slot) =>
                            {
                                Some((id, slot))
                            }
                            _ => None,
                        });
                        match under {
                            Some(under) if !chain.contains(&under) => chain.push(under),
                            _ => break,
                        }
                    }
                    chain
                }
                BackboneLayout::Encoder => Vec::new(),
            };
            let mut logits_row_bytes: u64 = 0;
            // The extents each colour hosts, each once (by its spelling, at the rows' parameters):
            // those its `Colour::BYTES` is the largest of, and those another size covers — the
            // logits rows (`logits_row_bytes`), the tiles a bucket that plays no result never
            // commits, the embedded hidden colour 0 is (`arena_colours!`).
            let no_slots =
                || vec![BTreeMap::<String, (TokenStream, bool)>::new(); num_slots as usize];
            let (mut sized, mut unsized_) = (no_slots(), no_slots());
            let extent = |shape: &scratchy_forward_compiler_frontend::dim::Shape| {
                let at = arena_extent(shape, &quote!(M), &quote!(S))
                    .unwrap_or_else(|e| panic!("[metal arena] {}: m={m}: {e}", model.source_stem));
                (at, computes_over_rows(shape))
            };
            for ((tile_id, out_slot), color) in slots.iter() {
                let node = fuf.get(tile_id);
                let shape = &node.outputs[out_slot as usize];
                let e = extent(shape);
                let value = scratchy_subtile::handoff::ArenaValue::Tile {
                    tile: tile_id.0,
                    out: out_slot,
                };
                metal_arena_types.value(value, &e);
                if !plays_result && !commit_tiles.contains(&tile_id) {
                    unsized_[color as usize].insert(e.0.to_string(), e);
                } else if logits_tiles.contains(&(tile_id, out_slot)) {
                    // f16 = 2 bytes/element; metal kernels are f16-only.
                    let dims = scratchy_forward_compiler_macro::weight_vocab::eval_shape_with(
                        shape, &bp_bounds,
                    )
                    .expect("a tile output names a bound the model lacks — codegen invariant");
                    let row: u64 = dims.iter().skip(1).product();
                    logits_row_bytes = logits_row_bytes.max(row.saturating_mul(2));
                    unsized_[color as usize].insert(e.0.to_string(), e);
                } else {
                    sized[color as usize].insert(e.0.to_string(), e);
                }
            }
            let embedded = scratchy_subtile::handoff::ArenaValue::Source(0);
            if let (Ok(shape), Some(zero)) =
                (arena_value_shape(fuf, embedded), unsized_.first_mut())
            {
                let e = extent(shape);
                metal_arena_types.value(embedded, &e);
                zero.insert(e.0.to_string(), e);
            }
            for (sized, unsized_) in sized.iter().zip(&mut unsized_) {
                unsized_.retain(|e, _| !sized.contains_key(e));
            }
            metal_arena_slots = metal_arena_slots.max(num_slots);
            // The bucket's arena: each slot's colour type, and the arena of them.
            let colours: Vec<Ident> = (sized.iter().zip(&unsized_).enumerate())
                .map(|(slot, (sized, unsized_))| {
                    let mut markers = |extents: &BTreeMap<String, (TokenStream, bool)>| {
                        let at = extents.values();
                        at.map(|at| metal_arena_types.extent(at))
                            .collect::<Vec<_>>()
                    };
                    let (sized, unsized_) = (markers(sized), markers(unsized_));
                    metal_arena_types.colour(slot as u32, &sized, &unsized_)
                })
                .collect();
            let arena = metal_arena_types.arena(&colours);
            let colours = colours.iter().map(Ident::to_string).collect::<Vec<_>>();
            (
                num_slots,
                terminal_slot,
                backbone_slot,
                logits_row_bytes,
                (arena, colours),
            )
        };
        // The narrow band's facts: the shared tuple the metal front-end swap wrote.
        let narrow = band_facts(*num_slots_b, *terminal_slot_b, *backbone_slot_b, slots_b);
        // The wide band's: its own canonical's when the bands fold differently at this bucket,
        // the narrow's twin when they fold the same (no routing ops, or the fold refused) —
        // either way the pool picks one row per bucket by its device's band.
        // `None`: the narrow's twin, whose arena it shares.
        let wide = (metal_steps.get(&canonical).and_then(|c| c.wide.as_ref())).map(|wide| {
            band_facts(
                wide.colours.get(),
                wide.result.index(),
                wide.hidden.0,
                &wide.arena,
            )
        });
        // Bake this bucket's tape rungs at expansion — one per device
        // generation, addressing and KV cap —
        // every fact baked; the pool picks one. See static_tape.rs.
        let tapes_static_toks = {
            let mc = &model_facts;
            // A canonical metal has no kernel for (`[m2-eq] … REFUSED`: it has no steps) bakes NO
            // variants, so `MetalWorkerPool::for_buckets` refuses at load (`NoRung`), naming
            // the bucket. Baking its empty step tape instead would build VALID empty-command tapes:
            // the forward would no-op and the tail would index the arena out of bounds.
            let tapes_expr = match metal_steps.get(&canonical) {
                None => {
                    eprintln!(
                        "[metal static tape] {}: bucket_m={m}: front-end REFUSED this canonical — \
                         baking an empty variant list so the pool refuses at load",
                        model.source_stem
                    );
                    quote! { &[] }
                }
                Some(classed) => {
                    use crate::static_tape::{BandArena, BucketRows};
                    // Each band's colour types by slot, at the bucket's rows; a wide band that
                    // folds as the narrow one does is its twin.
                    let rows = BucketRows::At {
                        m: m as u32,
                        sk: wp.sk_bucket as u32,
                    };
                    let band_arena = |(_, colours): &(Ident, Vec<String>)| BandArena {
                        colours: colours.clone(),
                        rows,
                    };
                    let narrow_arena = band_arena(&narrow.4);
                    let wide_arena = band_arena(&wide.as_ref().unwrap_or(&narrow).4);
                    let input = crate::static_tape::BucketLowerInput {
                        steps: &classed.narrow.steps,
                        wide_band: classed
                            .wide
                            .as_ref()
                            .map(|wide| crate::static_tape::WideBand {
                                steps: &wide.steps,
                                num_arena_slots: wide.colours.get(),
                                operands: &wide.operands,
                                arena: &wide_arena,
                            }),
                        bucket_m: m as u32,
                        // The door runs a request in the smallest bucket holding it.
                        fewest_rows: (num_tokens_points.iter().rfind(|&&below| below < m))
                            .map_or(std::num::NonZeroU32::MIN, |&below| {
                                std::num::NonZeroU32::MIN.saturating_add(below as u32)
                            }),
                        num_arena_slots: *num_slots_b,
                        rotary: metal_rotary,
                        cap_ladder: &metal_cap_ladder,
                        operands: &classed.narrow.operands,
                        arena: &narrow_arena,
                        // What each value its steps name is, as its colour hosts it.
                        extents: &metal_arena_types.values,
                    };
                    crate::static_tape::bake_bucket_tapes(mc, &input, &mut metal_tape_cmds)
                        .unwrap_or_else(|e| {
                            panic!(
                                "[metal static tape] {}: bucket_m={m}: {e}",
                                model.source_stem
                            )
                        })
                }
            };
            let ident = bucket_static_ident("METAL_TAPES_M", wp);
            metal_arena_bytes_statics.push(quote! {
                #[cfg(scratchy_target = "metal")]
                static #ident:
                    &[::scratchy_target_metal::tape::lowered::ClassedTape] = #tapes_expr;
            });
            quote! { #ident }
        };
        // The weight bytes a forward of the bucket reads (`MetalStepTape::weight_bytes`).
        let (fixed, per_row) = (metal_steps.get(&canonical))
            .map(|classed| classed.narrow.steps.weight_bytes())
            .map_or((0, 0), |b| (b.fixed, b.per_row));
        let weight_bytes_toks = {
            let (fixed, per_row) = (
                proc_macro2::Literal::u64_unsuffixed(fixed),
                proc_macro2::Literal::u64_unsuffixed(per_row),
            );
            quote! {
                ::scratchy_target_metal::tape::step::WeightBytes { fixed: #fixed, per_row: #per_row }
            }
        };
        // The model's baked kernels (`CommandPool::into_tokens`).
        let kernels_toks = quote! { METAL_KERNELS };
        // One row per fold band — the wide band's statics under its own names, the tapes and
        // kernels shared: the pick keeps the row whose band the device's class lowers.
        // A wide band that folds as the narrow one does is its twin.
        let band_rows = [
            ("Narrow", &narrow),
            ("Wide", wide.as_ref().unwrap_or(&narrow)),
        ];
        for (band, (num_slots, terminal_slot, backbone_slot, logits_row_bytes, (arena, _))) in
            band_rows
        {
            let num_slots_lit = proc_macro2::Literal::u32_unsuffixed(*num_slots);
            let terminal_slot_lit = proc_macro2::Literal::u32_unsuffixed(*terminal_slot);
            let backbone_slot_lit = proc_macro2::Literal::u32_unsuffixed(*backbone_slot);
            let logits_row_bytes_lit = proc_macro2::Literal::u64_unsuffixed(*logits_row_bytes);
            // The band row's arena at the bucket's rows: each slot's bytes are its colour's.
            let rows = |n: u64| {
                let path = scratchy_tensors::typed::unsigned_alias_path(n);
                (path.parse::<TokenStream>()).unwrap_or_else(|e| {
                    panic!("[metal arena] {}: rows `{path}`: {e}", model.source_stem)
                })
            };
            let (m_rows, sk_rows) = (rows(m), rows(wp.sk_bucket));
            let arena_bytes = quote! {
                <__arena::#arena<#m_rows, #sk_rows> as ::scratchy_target_metal::tape::typed::Arena>
                    ::BYTES
            };
            let band_ident = proc_macro2::Ident::new(band, proc_macro2::Span::call_site());
            let bucket_type = format_ident!("B{}", metal_bucket_types.len());
            metal_bucket_types.push(quote! {
                #bucket_type = (#m_rows, #band_ident, super::__arena::#arena<#m_rows, #sk_rows>)
            });
            metal_bucket_entries.push(quote! {
                ::scratchy_target_metal::interpreter::metal::MetalBucketSpec {
                    bucket_m: #bucket_m_lit,
                    band: ::scratchy_target_metal::interpreter::metal::FoldBand::#band_ident,
                    num_arena_slots: #num_slots_lit,
                    terminal_slot: #terminal_slot_lit,
                    backbone_slot: #backbone_slot_lit,
                    arena_bytes: #arena_bytes,
                    logits_row_bytes: #logits_row_bytes_lit,
                    tapes: #tapes_static_toks,
                    kernels: #kernels_toks,
                    plays_result: #plays_result,
                    weight_bytes: #weight_bytes_toks,
                },
            });
        }
    }

    // THE ARENA RANKS: the slots by size at their largest bucket, largest first, ties by slot —
    // the order in which another model whose forwards never overlap this one's shares its arena
    // (`ArenaRanks`): every slot as a guest, all but the buckets' final hidden states as a host.
    // Read off `METAL_BUCKETS` as their `static` compiles (`RankedSlots`): each slot's bytes are
    // its colours'.
    let metal_ranked_slots = proc_macro2::Literal::usize_unsuffixed(metal_arena_slots as usize);
    let metal_arena_types = metal_arena_types.tokens();
    // An MTP head's body reads its target's final hidden rows (`RowsExtern::TargetHidden`).
    let reads_target_hidden = fuf_reads_target_hidden(fuf);
    // How the model's forwards reach the device ([`SetRole`]), its role's one statement: a head's
    // only onto its target's command buffer, every other model's through its own.
    let set_role = match reads_target_hidden {
        true => quote! { ::scratchy_target_metal::interpreter::metal::OntoSets },
        false => quote! { ::scratchy_target_metal::interpreter::metal::RingSets },
    };
    // A row of the rows a target captures for its DFlash2 drafter (model dtype, `slots · hidden`;
    // 0 on a model no drafter reads).
    let captured_row_bytes = {
        let hidden_size = model.bounds.get("hidden_size").copied().unwrap_or(0);
        let slots = (model
            .layer_sets
            .get(scratchy_forward_compiler_frontend::draft_capture::DRAFT_CAPTURE_LAYERS))
        .map_or(0, |s| s.members().len() as u64);
        slots * hidden_size * 2
    };
    let captured_row_bytes_lit =
        proc_macro2::Literal::usize_unsuffixed(captured_row_bytes as usize);
    metal_arena_bytes_statics.push(quote! {
        /// The model's arena: the colours and arenas its buckets' colourings make, and its slots
        /// ranked by their bytes.
        #[cfg(scratchy_target = "metal")]
        mod __arena {
            use super::__dims;
            use ::scratchy_tensors::typed::Act;
            #metal_arena_types
            /// [`super::METAL_BUCKETS`]' arena slots, ranked by the bytes their colours host.
            pub(super) static RANKED: ::scratchy_target_metal::interpreter::metal::RankedSlots<
                #metal_ranked_slots,
            > = ::scratchy_target_metal::interpreter::metal::RankedSlots::of(super::METAL_BUCKETS);
        }

        /// The model's buckets: each row of [`METAL_BUCKETS`] as a type, and the enum a forward's
        /// bucket is, chosen at the door (`scratchy_target_metal::interpreter::metal::bucket`).
        #[cfg(scratchy_target = "metal")]
        mod __buckets {
            ::scratchy_target_metal::baked_buckets! {
                pub enum Bucket { #(#metal_bucket_types),* }
            }
        }

        #[cfg(scratchy_target = "metal")]
        impl ::scratchy_target_metal::interpreter::metal::BakedBuckets for Weights {
            type Bucket = __buckets::Bucket;
            // How its forwards reach the device: a head's — a forward reading its target's hidden
            // states — only onto its target's command buffer; every other model's through command
            // buffers of its own.
            type Sets = #set_role;
            const CAPTURED_ROW_BYTES: usize = #captured_row_bytes_lit;
        }
    });

    // Largest `num_tokens` across all buckets — drives runtime
    // buffer sizing in the metal forward body's `RuntimeFactory`.
    let max_bucket_m_lit = {
        let max_m = num_tokens_points
            .iter()
            .copied()
            .max()
            .expect("at least one num_tokens point per canonical");
        proc_macro2::Literal::u32_unsuffixed(max_m as u32)
    };

    // The model's row inputs' bytes a row ([`RowInputs`]): what its step input sets size and its
    // forward writes, each zero (→ alloc's 16-byte floor, and no write) on a model that reads
    // none of it.
    // The width of the `TargetHidden` extern's rows: its target's hidden size — which a drafter
    // of its own width (Gemma 4's assistant) reads and exports at, its passes chained at.
    let target_hidden_width: u64 = model
        .bounds
        .get("backbone_hidden_size")
        .or_else(|| model.bounds.get("hidden_size"))
        .copied()
        .unwrap_or(0);
    // An MRoPE text decoder's (config carries `rope_scaling.mrope_section`) rotary width:
    // `partial_rotary_factor * head_dim` (Qwen3.5: 0.25*256 = 64), mirroring the rope-cache
    // builder / `ROT_DIM` fn-const. What its cos/sin rows are sized at and its recipe fills.
    let mrope_rot_dim: Option<u32> = model.mrope_section.map(|_| {
        let head_dim = u64::from(model.text.head_dim.get());
        model
            .scalars
            .get("partial_rotary_factor")
            .copied()
            .filter(|&f| (f - 1.0).abs() > 1e-9)
            .map(|f| (f * head_dim as f64).round() as u32)
            .unwrap_or(head_dim as u32)
    });
    let row_inputs: RowInputs<u64> = {
        use scratchy_target_metal::tape::lowered::RuntimeBindingKind as K;
        let vis_head_dim = model.bounds.get("vision_head_dim").copied().unwrap_or(0);
        let vis_in_features = model.bounds.get("vision_in_features").copied().unwrap_or(0);
        let vis_embed_dim = model.bounds.get("vision_embed_dim").copied().unwrap_or(0);
        let hidden_size = model.bounds.get("hidden_size").copied().unwrap_or(0);
        // An input's bytes a row: its `width` where a tape of the model binds it (a kernel of its
        // forward reads it), none where none does — a vision tower reads no splice rows, a
        // decoder no patches. A tape reading an input the model has no width for is a defect of
        // the bake.
        let row = |kind: K, width: u64| match metal_tape_cmds.reads(kind) {
            true if width > 0 => width,
            true => panic!(
                "[metal row inputs] {}: its tapes read {kind:?}, which it has no width for",
                model.source_stem
            ),
            false => 0,
        };
        RowInputs {
            vision_rope_freqs: row(K::VisionRopeFreqs, (vis_head_dim / 2) * 4),
            pixels: row(K::Pixels, vis_in_features * 2),
            pos_embeds: row(K::VisionPosEmbeds, vis_embed_dim * 2),
            target_hidden: row(K::TargetHidden, target_hidden_width * 2),
            // The multimodal splice's (`OpKind::MmEmbedSplice`, a decoder's after its embedding).
            mm_embeds: row(K::MmEmbeds, hidden_size * 2),
            mm_dst_rows: row(K::MmDstRows, 4),
            // Model dtype (f16/bf16 → 2 bytes).
            mrope_cos_sin: row(
                K::MropeCosSin,
                mrope_rot_dim.map_or(0, |rot_dim| u64::from(rot_dim) * 2),
            ),
        }
    };
    let row_inputs_layout = row_inputs.layout_args();
    // The rows a target captures for its DFlash2 drafter (model dtype, `[max_m, slots · hidden]`;
    // 0 on a model no drafter reads), and a drafter's block (its drafts and their anchor).
    let (draft_capture_bytes_lit, draft_rows_lit) = {
        let max_m = num_tokens_points.iter().copied().max().unwrap_or(0);
        let rows = *model.bounds.get("spec_drafts").unwrap_or(&0) + 1;
        let bytes = max_m * captured_row_bytes;
        (
            proc_macro2::Literal::u64_unsuffixed(bytes),
            proc_macro2::Literal::u64_unsuffixed(rows),
        )
    };

    // Width of ONE row of the terminal arena slot, baked at
    // macro-expansion time: the metal forward shapes its returned
    // `OwnedTensor` as `[num_tokens, width]` over that slot, and the
    // argmax kernel strides by it.
    //
    // Decoder layouts terminate in the lm_head Gemm, so the width is
    // `vocab_size`. ENCODER layouts (ModernBERT and every
    // `#[vision_forward]` body) have no lm_head — the terminal slot
    // holds hidden states, so the width is `hidden_size`. Using vocab
    // there would stride rows by ~65x the real row and read past the
    // slot. Vision-only encoders carry no vocab at all and would get
    // 0. Cuda builds skip the constant entirely.
    let logits_width = match layout {
        BackboneLayout::Decoder => model.bounds.get("vocab_size").copied().unwrap_or(0),
        BackboneLayout::Encoder => model.bounds.get("hidden_size").copied().unwrap_or(0),
    };
    let vocab_size_lit = proc_macro2::Literal::u64_unsuffixed(logits_width);
    // The rows of the terminal slot a forward leaves for its caller: a decoder's logits of the
    // rows its step samples, at the front; an encoder's hidden state at every row.
    let terminal_rows = match layout {
        BackboneLayout::Decoder => quote! { inputs.sampled_rows.len() },
        BackboneLayout::Encoder => quote! { inputs.num_tokens().get() as usize },
    };
    // The terminal slot a forward leaves, of `buffer` in `dtype`: a decoder's logits of its `rows`
    // sampled rows, an encoder's hidden state at each of its `rows` tokens.
    let terminal_slot = match layout {
        BackboneLayout::Decoder => quote! {
            ::scratchy_target_metal::model::TerminalSlot::logits(
                buffer,
                ::scratchy_target_metal::model::SampledRowCount(rows as u32),
                ::scratchy_target_metal::tape::ids::LogitsWidth(METAL_VOCAB_SIZE as u32),
                dtype,
            )
        },
        BackboneLayout::Encoder => quote! {
            ::scratchy_target_metal::model::TerminalSlot::hidden(
                buffer,
                ::scratchy_target_metal::tape::ids::NumTokens(rows as u32),
                ::scratchy_target_metal::tape::ids::HiddenSize(METAL_VOCAB_SIZE as u32),
                dtype,
            )
        },
    };

    // Per-forward MRoPE cos/sin override builder, spliced into the metal
    // `forward` / `forward_with_metal_followup` bodies just before
    // `ForwardInputs`. Only MRoPE text decoders (config carries
    // `rope_scaling.mrope_section`) build the per-token band-split table
    // and switch the rope kernel to identity positions (option (b)):
    // `positions[t] = t` indexes row `t` of the table, so the unmodified
    // 1D rope kernel reads the right (T/H/W band-split) cos/sin without an
    // in-kernel band-split. The worker's `resolve_bindings` redirects the
    // baked `WeightBundleKind::CosSin` pointer to `runtime.mrope_cos_sin`
    // under the same `W::MROPE_SECTION` gate. Every 1D-rope arch keeps
    // `positions` untouched and passes `mrope_cos_sin: None`. The `[3, n]`
    // vs broadcast `[n]` positions are the two variants of the step's
    // `Positions` (the worker hands `Mrope` only when image tokens are present).
    // MRoPE (Qwen3.5-VL): the per-token rotary cos/sin rows a forward reads in place of the
    // position-indexed cache, built on the host from its positions (`metal_rope_rows`); `None` on
    // 1D-rope arches, whose rope reads the positions. Keyed on the input set's room for them
    // (`row_inputs.mrope_cos_sin`), as the forward's write of them is.
    let (metal_rope_recipe_fn, mrope_runtime_block) = match (model.mrope_section.zip(mrope_rot_dim))
        .filter(|_| row_inputs.mrope_cos_sin > 0)
    {
        Some(([t, h, w], rot_dim_val)) => {
            let rope_theta_val: f64 = model.text.rope_theta.get();
            // inv_freq[i] = 1 / θ^(2i/rot_dim) — the RotaryCache builder's, each an exact literal
            // of its bits.
            let inv_freq = (0..rot_dim_val / 2).map(|i| {
                let f = 1.0 / rope_theta_val.powf(2.0 * f64::from(i) / f64::from(rot_dim_val));
                let bits = proc_macro2::Literal::u64_suffixed(f.to_bits());
                quote! { f64::from_bits(#bits) }
            });
            let t_lit = proc_macro2::Literal::u32_unsuffixed(t);
            let h_lit = proc_macro2::Literal::u32_unsuffixed(h);
            let w_lit = proc_macro2::Literal::u32_unsuffixed(w);
            let rot_dim_lit = proc_macro2::Literal::u32_unsuffixed(rot_dim_val);
            let rope_rows_fn = quote! {
                /// The model's MRoPE rotary table: what a forward's per-token cos/sin rows are
                /// filled from.
                #[cfg(scratchy_target = "metal")]
                static METAL_MROPE_TABLE: ::scratchy_target_metal::interpreter::metal::MropeTable =
                    ::scratchy_target_metal::interpreter::metal::MropeTable {
                        rot_dim: ::scratchy_target_metal::tape::ids::RotDim(#rot_dim_lit),
                        section: [#t_lit, #h_lit, #w_lit],
                        inv_freq: &[#(#inv_freq),*],
                        dtype: <Weights as ::scratchy_forward_compiler::CanonicalParams>::FACTS.act_dtype(),
                    };

                /// Each row's own index, as many as the largest bucket's rows: the positions an
                /// MRoPE forward's rope reads its per-token rows at.
                #[cfg(scratchy_target = "metal")]
                static METAL_IDENTITY_POSITIONS: [u32; #max_bucket_m_lit] = {
                    let mut positions = [0u32; #max_bucket_m_lit];
                    let mut i = 0;
                    while i < positions.len() {
                        positions[i] = i as u32;
                        i += 1;
                    }
                    positions
                };

                /// The rotary cos/sin rows a forward at `positions` (one a token, or MRoPE's
                /// `[3, n]`) reads in place of the position-indexed cache — its positions then each
                /// row's own index — as their recipe.
                #[cfg(scratchy_target = "metal")]
                pub fn metal_rope_recipe(
                    positions: ::scratchy_target_metal::interpreter::metal::Positions<'_>,
                ) -> ::core::option::Option<::scratchy_target_metal::interpreter::metal::RopeRows<'_>> {
                    ::core::option::Option::Some(::scratchy_target_metal::interpreter::metal::RopeRows {
                        positions,
                        table: &METAL_MROPE_TABLE,
                    })
                }
            };
            let runtime_block = quote! {
                let rope_rows = rows.tokens().and_then(|__t| metal_rope_recipe(__t.positions()));
                let rows = match (rope_rows, rows) {
                    (
                        ::core::option::Option::Some(_),
                        ::scratchy_target_metal::interpreter::metal::ForwardRows::Tokens(__t),
                    ) => ::scratchy_target_metal::interpreter::metal::ForwardRows::Tokens(__t.at_positions(
                        ::scratchy_target_metal::interpreter::metal::Positions::Flat(
                            &METAL_IDENTITY_POSITIONS[..__t.num_tokens().get() as usize],
                        ),
                    )),
                    (_, __rows) => __rows,
                };
            };
            (rope_rows_fn, runtime_block)
        }
        None => (
            quote! {
                /// None: this model's rope reads the positions.
                #[cfg(scratchy_target = "metal")]
                pub fn metal_rope_recipe(
                    _positions: ::scratchy_target_metal::interpreter::metal::Positions<'_>,
                ) -> ::core::option::Option<::scratchy_target_metal::interpreter::metal::RopeRows<'_>> {
                    ::core::option::Option::None
                }
            },
            // Its forward writes no cos/sin rows (`row_inputs.mrope_cos_sin` is zero).
            TokenStream::new(),
        ),
    };
    // What the forward writes into each row input its set holds room for (`row_inputs`).
    let row_input_fields = {
        // A `ctx` view's bytes, as the worker copies them verbatim: a vision tower's f32 angles
        // and model-dtype patches and positional embeddings, an MTP head's target hidden rows,
        // the splice's vision embeddings — each `None` on a step that carries none.
        let view = |field: &str| {
            let field = format_ident!("{field}");
            quote! {
                ctx.#field.map(|tv| {
                    ::std::slice::from_raw_parts(
                        tv.as_raw().raw_ptr() as *const u8,
                        tv.as_raw().size_bytes(),
                    )
                })
            }
        };
        row_inputs.forward_fields(RowInputs {
            vision_rope_freqs: view("vision_rope_freqs"),
            pixels: view("pixels"),
            pos_embeds: view("pos_embeds"),
            target_hidden: view("target_hidden"),
            mm_embeds: view("mm_embeds"),
            // Every forward of a splicing body writes them (all-`u32::MAX` for a text-only
            // batch): its splice command reads `MAX` (= skip) for a non-image row, where an
            // unwritten buffer would scatter garbage into the residual. A recipe the pool writes
            // in place.
            mm_dst_rows: quote! {
                ::core::option::Option::Some(
                    ::scratchy_target_metal::interpreter::metal::MmDstRows {
                        rows: rows.num_tokens(),
                        patches: ctx.embed_patches,
                    },
                )
            },
            // The MRoPE block's recipe (`mrope_runtime_block`).
            mrope_cos_sin: quote!(rope_rows),
        })
    };

    // What it lends or borrows: a head (its body reads the target's hidden rows) is lent its
    // target's weights, which the target's load stored; any other model may lend its own packed
    // codes, by the name a lend relocates (its on-disk prefix, its storage's codes suffix).
    let lent_fields = lent_fields.unwrap_or_default();
    let borrowed: std::collections::BTreeSet<String>;
    let lendable: Vec<(String, String)>;
    let lent = if reads_target_hidden {
        borrowed = (lent_fields.iter()).map(|(_, base)| base.clone()).collect();
        crate::canonical::Lent::Borrows(&borrowed)
    } else {
        lendable = (lent_fields.iter())
            .filter_map(|&(w, ref base)| {
                let prefix = lent_weight_prefix(program, fuf, model, w)?;
                let qc = model.quantization.as_ref()?;
                let storage = scratchy_forward_compiler_macro::quantization::role_storage_in(
                    program, qc, &prefix, None,
                )?;
                Some((format!("{prefix}.{}", storage.codes.suffix), base.clone()))
            })
            .collect();
        crate::canonical::Lent::Lends(&lendable)
    };
    // The fields that hold one tensor for every layer: each weight they hold read at no layer.
    let unindexed: std::collections::BTreeSet<String> =
        (tape_accessors_for_struct.iter().flatten())
            .filter(|a| a.source_weights.iter().all(|(_, index)| index.is_none()))
            .map(|a| a.name.to_string())
            .collect();
    // The model's binder: every slot its played tapes read, straight off its field.
    let slots = metal_tape_cmds.slots();
    let binder = (metal_sources.binder(
        &resolver.typed,
        &dims,
        metal_tape_cmds.bound(),
        slots.blocks(),
        &lent,
        &unindexed,
    ))
    .unwrap_or_else(|e| panic!("[metal binder] {}: {e}", model.source_stem));
    {
        let table = metal_tape_cmds
            .into_tokens(
                &slots,
                &resolver.typed,
                &resolver.named,
                &dims.weight_markers,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "[metal static tape] {}: command table: {e}",
                    model.source_stem
                )
            });
        metal_arena_bytes_statics.push(table);
    }
    {
        let mc = &model_facts;
        // A multi-token-prediction head (its body reads the target's hidden rows) chains its
        // passes on the device.
        let head = reads_target_hidden.then(|| {
            let drafts = model.bounds.get("spec_drafts").copied();
            let drafts =
                u32::try_from(drafts.expect("an MTP head's spec_drafts")).expect("drafts fit u32");
            let hidden = u32::try_from(target_hidden_width).expect("hidden width fits u32");
            (drafts, hidden)
        });
        let vocab_suffix = metal_vocab_suffix(program, fuf, model, mc);
        metal_arena_bytes_statics.push(metal_off_tape_tokens(logits_width, mc, head, vocab_suffix));
    }
    // The entry points of the model's role ([`SetRole`]): a model of its own's commits, or a
    // head's forwards onto its target's command buffer — only the one its pool has.
    let role_entries = match reads_target_hidden {
        true => quote! {
        /// One forward encoded onto `encoder` — another model's command buffer, committed through
        /// its pool's ring slot `slot`, after that model's forward, whose outputs
        /// `ctx.device_inputs` read — with its input writes at its head
        /// (`MetalWorkerPool::forward_onto`). The returned `Onto` holds its worker out of the pool
        /// until it drops, once that command buffer is done.
        ///
        /// # Safety
        /// Every view `ctx` holds points at live memory of the shapes it names.
        #[cfg(scratchy_target = "metal")]
        pub unsafe fn forward_onto<'w>(
            wm: &'w Weights,
            ctx: &::scratchy_target_metal::OntoCtx<'_>,
            device: &mut crate::__gpu::GpuDevice,
            num_tokens: ::scratchy_target_metal::tape::ids::NumTokens,
            encoder: &::scratchy_target_metal::model::ProtocolObject<
                dyn ::scratchy_target_metal::model::MTL4ComputeCommandEncoder,
            >,
            slot: ::scratchy_target_metal::model::RingSlot,
        ) -> ::core::result::Result<::scratchy_target_metal::interpreter::metal::Onto<'w>, ::scratchy_target_metal::interpreter::metal::ForwardError> {
            unsafe {
                resident_metal_pool(wm, ctx.ctx(), device)
                    .forward_onto(ctx, num_tokens, encoder, slot)
            }
        }

        /// What this model's forwards onto another's command buffer read of it, through its pool
        /// (`Onto::then`, `Onto::outputs`): the inputs it builds, and its logits' width.
        #[cfg(scratchy_target = "metal")]
        impl ::scratchy_target_metal::interpreter::metal::ForwardsOnto for Weights {
            const VOCAB: u32 = METAL_VOCAB_SIZE as u32;

            unsafe fn with_forward_inputs<R>(
                stride: ::scratchy_target_metal::interpreter::metal::TokenStride,
                ctx: &crate::__gpu::ForwardCtx<'_>,
                num_tokens: ::scratchy_target_metal::tape::ids::NumTokens,
                run: impl FnOnce(&::scratchy_target_metal::interpreter::metal::ForwardInputs<'_>) -> R,
            ) -> R {
                unsafe { with_forward_inputs(stride, ctx, u64::from(num_tokens.get()), run) }
            }
        }


        /// This model's entry point, as a model whose forwards are only played onto another's
        /// command buffer reaches it (`MetalWeights::forwards`).
        #[cfg(scratchy_target = "metal")]
        impl ::scratchy_target_metal::OntoForwards for Weights {
            unsafe fn metal_forward_onto<'w>(
                &'w self,
                ctx: &::scratchy_target_metal::OntoCtx<'_>,
                device: crate::__gpu::ForwardDeviceHandle<'_>,
                num_tokens: ::scratchy_target_metal::tape::ids::NumTokens,
                encoder: &::scratchy_target_metal::model::ProtocolObject<
                    dyn ::scratchy_target_metal::model::MTL4ComputeCommandEncoder,
                >,
                slot: ::scratchy_target_metal::model::RingSlot,
            ) -> ::core::result::Result<::scratchy_target_metal::interpreter::metal::Onto<'w>, ::scratchy_target_metal::interpreter::metal::ForwardError> {
                let device: &mut crate::__gpu::GpuDevice = unsafe { device.as_mut() };
                unsafe { forward_onto(self, ctx, device, num_tokens, encoder, slot) }
            }
        }
        },
        false => quote! {
        /// Per-canonical metal forward dispatch. Lazy-inits
        /// `weights.metal_pool` on the first call (factory closure
        /// captures the per-layer `metal::Buffer` Arc-handles from
        /// `ctx.kv_cache` and the `MAX_BLOCKS_PER_SEQ` block-table
        /// stride from `<Weights as CanonicalParams>`); on every call
        /// hands the host input slices `ctx` borrows to
        /// `MetalWorkerPool::forward`, and copies the tape_index's
        /// terminal arena slot out as a fresh `OwnedTensor` of
        /// `[num_tokens, vocab_size]` f16 logits.
        #[cfg(scratchy_target = "metal")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn forward(
            wm: &Weights,
            ctx: &crate::__gpu::ForwardCtx,
            device: &mut crate::__gpu::GpuDevice,
            num_tokens: u64,
        ) -> crate::__gpu::OwnedTensor {
            unsafe { forward_with_metal_followup(wm, ctx, device, num_tokens, None) }
                .map(::scratchy_target_metal::model::TerminalSlot::into_owned)
                .unwrap_or_else(|e| ::core::panic!("{e}"))
        }

        /// Same as [`forward`] but takes an optional encoder-tail hook
        /// that's invoked on the same MTL4 compute encoder used to
        /// encode the forward, AFTER the bucket dispatches and BEFORE
        /// `endEncoding`. Lets the caller (the executor's argmax
        /// dispatch, today) append its own dispatches onto the same
        /// CB so forward + tail share one commit and one host wait.
        #[cfg(scratchy_target = "metal")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn forward_with_metal_followup(
            wm: &Weights,
            ctx: &crate::__gpu::ForwardCtx,
            device: &mut crate::__gpu::GpuDevice,
            num_tokens: u64,
            followup: ::core::option::Option<::scratchy_target_metal::model::MetalForwardFollowup<'_>>,
        ) -> ::core::result::Result<::scratchy_target_metal::model::TerminalSlot, ::scratchy_target_metal::model::GpuExecutionFailed> {
            let pool = resident_metal_pool(wm, ctx, device);
            // A guest's slots are its host's, which may be sparse: the host reads none of them.
            assert!(
                ctx.hidden_out.is_none()
                    || pool.role() != ::scratchy_target_metal::interpreter::metal::ArenaRole::Guest,
                "a forward asked the host for hidden rows of a pool that runs in another's arena \
                 (an MTP head's)"
            );

            // ── Run forward, hand back its terminal slot ──────────
            //
            // The pool picks the tape_index from `num_tokens`, runs
            // `executeCommandsInBuffer`, waits for completion, then invokes
            // the closure with `&MetalWorker` + the bucket. The
            // bucket's terminal arena slot holds the lm_head output —
            // the logits of the rows the step samples, at its front;
            // the caller gets that buffer's handle (a reference-count
            // clone — no copy) as a `TerminalSlot`, and reads
            // `[sampled rows, vocab_size]` logits without taking
            // ownership of the worker's arena.
            with_forward_inputs(pool.stride(), ctx, num_tokens, |inputs| {
                let n = inputs.num_tokens().get() as usize;
                let rows = #terminal_rows;
                // Adapter: pool's tail receives `(encoder, worker, runtime, bucket, slot)`
                // and returns `Result<(), ForwardError>`. The public hook, the caller's borrowed
                // `FnMut` (`MetalForwardFollowup::call`, by value: once), is
                // `(encoder, FollowupOutputs) -> Result<(), String>`.
                // Resolve the outputs from the worker's arena, its runtime bindings and the
                // canonical's compile-time vocab; map error variants.
                let tail_adapter = followup.map(|f| {
                    move |enc: &::scratchy_target_metal::model::ProtocolObject<
                              dyn ::scratchy_target_metal::model::MTL4ComputeCommandEncoder,
                          >,
                          worker: &::scratchy_target_metal::interpreter::metal::MetalWorker<Weights>,
                          runtime: &::scratchy_target_metal::interpreter::metal::RuntimeBindings<
                              ::scratchy_target_metal::interpreter::metal::RingSets,
                          >,
                          bucket: &__buckets::Bucket,
                          slot: ::scratchy_target_metal::model::RingSlot|
                          -> ::core::result::Result<
                        (),
                        ::scratchy_target_metal::interpreter::metal::ForwardError,
                    > {
                        let spec = ::scratchy_target_metal::interpreter::metal::Buckets::row(bucket);
                        // Its final hidden states, and a DFlash2 head's target's captured rows: a
                        // row each of the bucket's rows.
                        let target = ::scratchy_target_metal::interpreter::metal::target_rows(
                            worker, runtime, bucket,
                        );
                        let outputs = ::scratchy_target_metal::model::FollowupOutputs {
                            logits: &worker.arena[spec.terminal_slot as usize],
                            hidden: target.hidden,
                            captured: target.captured,
                            // The arena its guest (an MTP head) is built in: this pool's.
                            hosted: pool.hosted(),
                            rows: rows as u32,
                            vocab: METAL_VOCAB_SIZE as u32,
                            // The ring slot its command buffer is committed through.
                            slot,
                        };
                        f.call(enc, outputs).map_err(
                            ::scratchy_target_metal::interpreter::metal::ForwardError::Followup,
                        )
                    }
                });
                pool.forward_with_tail(
                    inputs,
                    |worker, bucket| {
                        let spec = ::scratchy_target_metal::interpreter::metal::Buckets::row(bucket);
                        use ::scratchy_target_metal::interpreter::metal::__re::MTLBuffer as _;
                        // The caller's rows of the final hidden states (an MTP head's next input),
                        // before the worker goes back to the pool and its arena is reused.
                        if let Some(h) = ctx.hidden_out {
                            let row_bytes =
                                <Weights as ::scratchy_forward_compiler::CanonicalParams>::FACTS.hidden().get() * 2;
                            let hidden = worker.arena[spec.backbone_slot as usize].contents();
                            let mut out = h.out.borrow_mut();
                            out.clear();
                            for &row in h.rows {
                                assert!((row as usize) < n, "hidden row {row} past the forward's {n} rows");
                                // SAFETY: the backbone slot holds `[n, HIDDEN_SIZE]` 2-byte rows (the
                                // bucket's arena is sized for at least `n`), and `row < n`.
                                out.extend_from_slice(unsafe {
                                    ::std::slice::from_raw_parts(
                                        (hidden.as_ptr() as *const u8).add(row as usize * row_bytes),
                                        row_bytes,
                                    )
                                });
                            }
                        }
                        // A sparse (private) slot the host cannot read is the GPU's argmax and
                        // sampler's to bind; a pool whose owner reads it on the host keeps the slot
                        // shared (`TerminalReads::Host`).
                        let buffer = worker.arena[spec.terminal_slot as usize].clone();
                        let dtype = match <Weights as ::scratchy_forward_compiler::CanonicalParams>::FACTS.act_dtype() {
                            ::scratchy_target_metal::interpreter::metal::MetalDtype::F16 =>
                                crate::__gpu::dtype::DType::F16,
                            ::scratchy_target_metal::interpreter::metal::MetalDtype::Bf16 =>
                                crate::__gpu::dtype::DType::BF16,
                        };
                        #terminal_slot
                    },
                    tail_adapter,
                )
            })
            // A command buffer the GPU failed (an out-of-memory, say) fails this step, not the
            // worker thread: the executor fails its requests and schedules again. Any other error
            // is an invariant the forward broke (no bucket fits, an input past its buffer,
            // KV not mapped), which still stops the server.
            .map_err(|e| match e {
                ::scratchy_target_metal::interpreter::metal::ForwardError::ExecutionFailed(_) => {
                    ::scratchy_target_metal::model::GpuExecutionFailed(e.to_string())
                }
                // Its `Display` names `MetalWorkerPool::forward` already.
                other => ::core::panic!("{other}"),
            })
        }

        /// Phase 6 chain entry point. Opens ONE MTL4 cmdbuf on the
        /// pool's MTL4 queue and invokes `body` with a
        /// [`ChainStepHandle`] adapter + the worker's runtime + the
        /// chain encoder. Caller drives K bucket forwards + per-iter
        /// argmax + chain_advance dispatches onto the same encoder;
        /// pool owns CB lifecycle (one commit, one host wait for
        /// the entire chain). Falls back to a clear error string when
        /// the bucket pick fails for the iter shape.
        ///
        /// `num_tokens` is the shape of EACH forward iter (constant
        /// across iters because the K-step decode shape is fixed).
        ///
        /// [`ChainStepHandle`]: ::scratchy_target_metal::model::ChainStepHandle
        #[cfg(scratchy_target = "metal")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn forward_chain_with_encoder(
            wm: &Weights,
            ctx: &crate::__gpu::ForwardCtx,
            device: &mut crate::__gpu::GpuDevice,
            num_tokens: u64,
            body: ::scratchy_target_metal::model::MetalChainBody<'_>,
        ) -> ::core::result::Result<(), ::scratchy_target_metal::interpreter::metal::ForwardError> {
            let pool = resident_metal_pool(wm, ctx, device);
            with_forward_inputs(pool.stride(), ctx, num_tokens, |inputs| {
                // The bucket of iter 0's tokens, at the door. The chain's shape is constant across
                // iters, so every iter plays it, at its tokens.
                let bucket = pool.bucket_for(inputs)?;
                let terminal_slot =
                    ::scratchy_target_metal::interpreter::metal::Buckets::row(&bucket).terminal_slot
                        as usize;
                let vocab = METAL_VOCAB_SIZE as u32;

                pool.with_chain_encoder(
                    inputs,
                    |worker, runtime, set, enc| {
                        // Concrete adapter that satisfies the non-generic
                        // `ChainStepHandle` trait. Holds the worker
                        // borrow + the bucket; calls
                        // `worker.run_bucket_mtl4` to encode one iter onto
                        // the encoder.
                        struct Adapter<'a, W: ::scratchy_forward_compiler::CanonicalParams
                            + ::scratchy_target_metal::interpreter::metal::BakedBuckets>
                        {
                            worker: &'a ::scratchy_target_metal::interpreter::metal::MetalWorker<W>,
                            set: ::scratchy_target_metal::interpreter::metal::SetIx<W::Sets>,
                            bucket: W::Bucket,
                            terminal_slot: usize,
                            vocab: u32,
                        }
                        impl<W: ::scratchy_forward_compiler::CanonicalParams
                            + ::scratchy_target_metal::interpreter::metal::BakedBuckets>
                            ::scratchy_target_metal::model::ChainStepHandle for Adapter<'_, W>
                        {
                            fn run_forward_step(
                                &self,
                                encoder: &::scratchy_target_metal::model::ProtocolObject<
                                    dyn ::scratchy_target_metal::model::MTL4ComputeCommandEncoder,
                                >,
                                num_seqs: u32,
                                sampled_rows: ::scratchy_target_metal::model::SampledRowCount,
                            ) -> ::core::result::Result<(), ::std::string::String> {
                                self.worker
                                    .run_bucket_mtl4(
                                        &self.bucket,
                                        num_seqs,
                                        sampled_rows,
                                        ::scratchy_target_metal::interpreter::metal::ForwardReads::Outputs,
                                        encoder,
                                        self.set,
                                    )
                                    .map_err(|e| format!("run_bucket_mtl4: {e:?}"))
                            }

                            fn logits_buf(
                                &self,
                            ) -> &::scratchy_target_metal::model::ProtocolObject<
                                dyn ::scratchy_target_metal::model::MTLBuffer,
                            > {
                                &self.worker.arena[self.terminal_slot]
                            }

                            fn vocab(&self) -> u32 { self.vocab }
                        }
                        let adapter = Adapter {
                            worker,
                            set,
                            bucket,
                            terminal_slot,
                            vocab,
                        };
                        // Erase the metal-typed `&InputSet` the chain reads behind the
                        // neutral handle so `MetalChainBody` (defined in the
                        // target-free compiler) names no metal-target type; the
                        // worker's body closure recovers `&InputSet`.
                        body(
                            &adapter,
                            ::scratchy_target_metal::model::MetalRuntimeHandle::new(
                                runtime.sets.get(set),
                            ),
                            enc,
                        )
                        .map_err(
                            ::scratchy_target_metal::interpreter::metal::ForwardError::Followup,
                        )
                    },
                )
            })
        }

        /// This model's entry points, as a model whose forwards commit their own command buffers
        /// reaches them (`MetalWeights::forwards`).
        #[cfg(scratchy_target = "metal")]
        impl ::scratchy_target_metal::RingForwards for Weights {
            unsafe fn forward(
                &self,
                ctx: crate::__gpu::ForwardCtxHandle<'_>,
                device: crate::__gpu::ForwardDeviceHandle<'_>,
                num_tokens: ::scratchy_target_metal::tape::ids::NumTokens,
            ) -> crate::__gpu::OwnedTensor {
                let ctx: &crate::__gpu::ForwardCtx = unsafe { ctx.as_ref() };
                let device: &mut crate::__gpu::GpuDevice = unsafe { device.as_mut() };
                unsafe { forward(self, ctx, device, u64::from(num_tokens.get())) }
            }

            unsafe fn forward_with_metal_followup(
                &self,
                ctx: crate::__gpu::ForwardCtxHandle<'_>,
                device: crate::__gpu::ForwardDeviceHandle<'_>,
                num_tokens: ::scratchy_target_metal::tape::ids::NumTokens,
                followup: ::core::option::Option<::scratchy_target_metal::model::MetalForwardFollowup<'_>>,
            ) -> ::core::result::Result<::scratchy_target_metal::model::TerminalSlot, ::scratchy_target_metal::model::GpuExecutionFailed> {
                let ctx: &crate::__gpu::ForwardCtx = unsafe { ctx.as_ref() };
                let device: &mut crate::__gpu::GpuDevice = unsafe { device.as_mut() };
                let num_tokens = u64::from(num_tokens.get());
                unsafe { forward_with_metal_followup(self, ctx, device, num_tokens, followup) }
            }

            unsafe fn metal_chain_with_encoder(
                &self,
                ctx: crate::__gpu::ForwardCtxHandle<'_>,
                device: crate::__gpu::ForwardDeviceHandle<'_>,
                num_tokens: ::scratchy_target_metal::tape::ids::NumTokens,
                body: ::scratchy_target_metal::model::MetalChainBody<'_>,
            ) -> ::core::result::Result<(), ::scratchy_target_metal::interpreter::metal::ForwardError> {
                let ctx: &crate::__gpu::ForwardCtx = unsafe { ctx.as_ref() };
                let device: &mut crate::__gpu::GpuDevice = unsafe { device.as_mut() };
                let num_tokens = u64::from(num_tokens.get());
                unsafe { forward_chain_with_encoder(self, ctx, device, num_tokens, body) }
            }
        }
        },
    };
    let role_entries = quote! {
        #role_entries

        /// This model's entry points, as its role has them (`MetalWeights::forwards`): its
        /// `BakedBuckets::Sets`'.
        #[cfg(scratchy_target = "metal")]
        pub fn forwards(wm: &Weights) -> ::scratchy_target_metal::Forwards<'_> {
            <<Weights as ::scratchy_target_metal::interpreter::metal::BakedBuckets>::Sets as
                ::scratchy_target_metal::interpreter::metal::SetRole>::forwards(wm)
        }
    };
    let metal_emission = quote! {
        #(#metal_arena_bytes_statics)*

        /// Per-canonical tape_index plan for the Metal pool. One row per
        /// `num_tokens` point per routed fold band (`FoldBand`), ordered ascending, a
        /// bucket's band rows adjacent. A pool keeps one band's rows (`pick_rung`), so its
        /// bucket index is no index into this table: a forward's slots come from its bucket's row
        /// (`Buckets::row`), the one the door chose.
        #[cfg(scratchy_target = "metal")]
        pub static METAL_BUCKETS:
            &[::scratchy_target_metal::interpreter::metal::MetalBucketSpec]
            = &[
                #(#metal_bucket_entries)*
            ];

        /// [`METAL_BUCKETS`]' baked rungs, which the worker picks the rung a pool runs on from
        /// before the pool exists: the KV pool's block-table width, the memory budget.
        #[cfg(scratchy_target = "metal")]
        pub static METAL_RUNGS: ::scratchy_target_metal::interpreter::metal::MetalRungs =
            ::scratchy_target_metal::interpreter::metal::MetalRungs {
                buckets: METAL_BUCKETS,
                // Checked against the buckets as this static compiles: every slot of every bucket
                // ranked once, and no bucket's final hidden states among the hosting ranks.
                ranks: __arena::RANKED.ranks(METAL_BUCKETS),
                door: ::scratchy_target_metal::interpreter::metal::bucket_row::<__buckets::Bucket>,
            };

        /// Largest `num_tokens` tape_index across [`METAL_BUCKETS`]. The
        /// metal forward body's `RuntimeFactory` allocates per-worker
        /// runtime buffers (input_ids/positions/slot_mapping/...) at
        /// `METAL_MAX_BUCKET_M * sizeof(u32)`.
        #[cfg(scratchy_target = "metal")]
        pub const METAL_MAX_BUCKET_M: u32 = #max_bucket_m_lit;

        /// Byte size of the rows a target captures for its DFlash2 drafter (model dtype
        /// `[max_bucket_m, slots · hidden]`). 0 on a model no drafter reads.
        #[cfg(scratchy_target = "metal")]
        pub const METAL_DRAFT_CAPTURE_BYTES: u64 = #draft_capture_bytes_lit;

        /// A DFlash2 drafter's block: its drafts and their anchor.
        #[cfg(scratchy_target = "metal")]
        pub const METAL_DRAFT_ROWS: u64 = #draft_rows_lit;

        /// The step inputs' bytes that follow from the model alone, each row input's at
        /// [`METAL_MAX_BUCKET_M`] rows, zero for an input the model reads none of: with the KV
        /// pool's block tables ([`metal_input_tables`]), what each step input set allocates and
        /// the memory budget prices.
        #[cfg(scratchy_target = "metal")]
        pub const METAL_INPUT_SET: ::scratchy_target_metal::interpreter::metal::InputSetLayout =
            ::scratchy_target_metal::interpreter::metal::InputSetLayout::of::<
                // Its role's ([`SetRole`]): a ring slot's each, or a head's one.
                <Weights as ::scratchy_target_metal::interpreter::metal::BakedBuckets>::Sets,
                METAL_MAX_BUCKET_M,
                // Its row inputs' bytes a row: a vision tower's angles, patches and positional
                // embeddings, an MTP head's target hidden rows, a splicing body's embeddings and
                // destination rows, an MRoPE decoder's cos/sin rows — the inputs its forward
                // writes.
                #row_inputs_layout
                METAL_DRAFT_ROWS,
            >();

        /// A step input set's row and KV inputs for a pool whose buckets the budget caps at
        /// `bucket_cap` rows (`None`: the compiled ladder's every bucket), over a KV pool of
        /// `groups` groups and `stride` blocks a row, for a batch of at most `decode_rows`
        /// sequences (`None`: a bucket's every row): what the factory sizes them by and the memory
        /// budget prices them at.
        #[cfg(scratchy_target = "metal")]
        pub fn metal_input_tables(
            bucket_cap: ::core::option::Option<u32>,
            groups: ::scratchy_target_metal::interpreter::metal::KvGroups,
            stride: ::scratchy_target_metal::tape::ids::MaxBlocksPerSeq,
            decode_rows: ::core::option::Option<::scratchy_target_metal::tape::ids::DecodeRows>,
        ) -> ::scratchy_target_metal::interpreter::metal::InputTables {
            METAL_INPUT_SET.tables(
                bucket_cap,
                groups,
                stride,
                decode_rows,
                // A full-attention block's tokens: span labels cover a row's blocks. None without
                // attention.
                <Weights as ::scratchy_forward_compiler::CanonicalParams>::FACTS
                    .attention()
                    .map(|a| a.global().page()),
            )
        }

        /// Width of one row of the terminal arena slot: `vocab_size`
        /// on decoder layouts (the lm_head Gemm's output),
        /// `hidden_size` on encoder layouts (no lm_head — the terminal
        /// IS the hidden state). The metal forward shapes its returned
        /// `OwnedTensor` as `[num_tokens, METAL_VOCAB_SIZE]` f16.
        #[cfg(scratchy_target = "metal")]
        pub const METAL_VOCAB_SIZE: u64 = #vocab_size_lit;

        /// The model's resident metal pool, built on its first forward.
        ///
        /// The factory closure captures (a) the metal device handle
        /// for runtime-buffer allocation, (b) the KV pool's block-table
        /// row stride and the serving batch, which size the block tables,
        /// (c) Arc-handle clones of the per-layer KV
        /// buffers from `ctx.kv_cache` so worker spawns inherit
        /// them without re-allocation. The closure is invoked
        /// once per worker spawn — the pool starts at size 1 so
        /// the first forward triggers the only factory invocation
        /// in single-worker configs. Every forward entry point
        /// reaches the pool through here, whichever runs first.
        #[cfg(scratchy_target = "metal")]
        fn resident_metal_pool<'w>(
            wm: &'w Weights,
            ctx: &crate::__gpu::ForwardCtx,
            device: &crate::__gpu::GpuDevice,
        ) -> &'w ::scratchy_target_metal::interpreter::metal::MetalWorkerPool<Weights> {
            use ::scratchy_forward_compiler::CanonicalParams as _;
            use ::scratchy_target_metal::interpreter::metal::__re::{Buffer, MTLResourceOptions};

            wm.metal_pool.get_or_init(|| {
                // The RoPE tables the pool binds, for the positions this KV cache's block table
                // reaches.
                let rope = wm.rope_tables(ctx, device)
                    .expect("Weights::rope_tables: RoPE table build failed");
                let num_layers = ctx.kv_cache.num_layers;
                // Reactive (chunked) KV pool: bind the per-layer
                // chunk-address TABLE buffers (device uint64 arrays of
                // chunk gpuAddresses), not the cache data. The KV
                // kernels deref `table[block_id / BLOCKS_PER_CHUNK]`.
                // The table buffer identity is stable across the
                // pool's life (chunk-set growth edits its contents, not
                // its binding), so baking its gpuAddress once is sound.
                let kv_k: ::std::vec::Vec<Buffer> = (0..num_layers)
                    .map(|l| ctx.kv_cache.k_chunk_table_mem(l).buffer().clone())
                    .collect();
                let kv_v: ::std::vec::Vec<Buffer> = (0..num_layers)
                    .map(|l| ctx.kv_cache.v_chunk_table_mem(l).buffer().clone())
                    .collect();
                // KV-cache groups (vLLM hybrid layout). Uniform models have a
                // single group with an all-zero layer→group map (byte-identical
                // to the pre-hybrid single block-table path); gemma4 SWA reports
                // its real group count + per-layer mapping through the pool.
                let num_kv_groups: usize = ctx.kv_cache.num_kv_groups();
                let kv_layer_to_group: ::std::vec::Vec<u32> =
                    ctx.kv_cache.layer_to_group_u32();
                // GDN (Gated-DeltaNet) persistent state buffers, captured per
                // (global) layer from `ctx.recurrent_state` for hybrid arches; empty
                // for non-hybrid. Non-linear layers reuse the first linear
                // layer's buffer as a never-bound placeholder (the
                // GatedDeltaNet lowering only emits GdnConvState/GdnSsmState on
                // linear layers, so the placeholder is never read).
                let (gdn_conv, gdn_ssm): (::std::vec::Vec<Buffer>, ::std::vec::Vec<Buffer>) =
                    match ctx.recurrent_state {
                        ::core::option::Option::Some(gp) => {
                            match (0..gp.num_layers).find(|&l| gp.is_linear(l)) {
                                ::core::option::Option::Some(f0) => {
                                    let fc = gp.conv_layer_mem(f0).buffer().clone();
                                    let fs = gp.ssm_layer_mem(f0).buffer().clone();
                                    let conv = (0..gp.num_layers)
                                        .map(|l| if gp.is_linear(l) {
                                            gp.conv_layer_mem(l).buffer().clone()
                                        } else { fc.clone() })
                                        .collect();
                                    let ssm = (0..gp.num_layers)
                                        .map(|l| if gp.is_linear(l) {
                                            gp.ssm_layer_mem(l).buffer().clone()
                                        } else { fs.clone() })
                                        .collect();
                                    (conv, ssm)
                                }
                                ::core::option::Option::None => {
                                    (::std::vec::Vec::new(), ::std::vec::Vec::new())
                                }
                            }
                        }
                        ::core::option::Option::None => {
                            (::std::vec::Vec::new(), ::std::vec::Vec::new())
                        }
                    };
                // Its draft lanes, the same way (`GdnStatePool::lanes`). A pool without lanes — a
                // model that drafts nothing, or one whose run drafts with nothing (no head found,
                // `--num-speculative-tokens 0`) — runs only plain steps (its slot allocator builds
                // no other: `GdnStepError::Drafts`), which never touch a lane, so a drafting
                // model's tapes bind the layer's own state buffers there, never read.
                let (gdn_lanes_conv, gdn_lanes_ssm): (
                    ::std::vec::Vec<Buffer>,
                    ::std::vec::Vec<Buffer>,
                ) = match ctx.recurrent_state {
                    ::core::option::Option::Some(gp) => {
                        let first = (0..gp.num_layers)
                            .find_map(|l| gp.conv_lanes_mem(l).zip(gp.ssm_lanes_mem(l)));
                        match first {
                            ::core::option::Option::Some((fc, fs)) => (0..gp.num_layers)
                                .map(|l| {
                                    let (c, s) = gp
                                        .conv_lanes_mem(l)
                                        .zip(gp.ssm_lanes_mem(l))
                                        .unwrap_or((fc, fs));
                                    (c.buffer().clone(), s.buffer().clone())
                                })
                                .unzip(),
                            ::core::option::Option::None => (gdn_conv.clone(), gdn_ssm.clone()),
                        }
                    }
                    ::core::option::Option::None => {
                        (::std::vec::Vec::new(), ::std::vec::Vec::new())
                    }
                };
                // A DFlash2 drafter's rings, the pool `ctx` lends (the sibling of
                // `recurrent_state`): `Some` exactly for a drafter.
                let __draft_rings: ::core::option::Option<(
                    ::std::vec::Vec<Buffer>,
                    ::std::vec::Vec<Buffer>,
                    Buffer,
                )> = ctx.draft_ring.map(|pool| {
                    let (keys, values) = (0..pool.num_layers())
                        .map(|l| {
                            let (k, v) = pool.layer(l);
                            (k.buffer().clone(), v.buffer().clone())
                        })
                        .unzip();
                    (keys, values, pool.windows().buffer().clone())
                });
                // Int8: captured so the 'static factory closure can provision the int8
                // store + scratch per worker for a model whose `KV_CODEC` is int8. Every
                // KV layer is coded at its class's geometry: group 0 is the full-context
                // class (`compute_hybrid_kv_layout`; a uniform model's every layer), any
                // other group a sliding one. A recurrent hybrid's layers that hold no KV
                // (`FACTS.kv_layers()`) get no store.
                let __int8_nb = ctx.kv_cache.num_blocks;
                let __int8_kv_layers = <Weights as ::scratchy_forward_compiler::CanonicalParams>::FACTS
                    .kv_layers()
                    .map(::scratchy_forward_compiler::model_facts::KvLayers::get);
                let __int8_layers: ::std::vec::Vec<
                    ::std::option::Option<::scratchy_forward_compiler::model_facts::HeadGeometry>,
                > = {
                    let __attention = <Weights as ::scratchy_forward_compiler::CanonicalParams>::FACTS
                        .attention();
                    ctx.kv_cache
                        .layer_to_group_u32()
                        .iter()
                        .zip(0u32..)
                        .map(|(&g, l)| {
                            let a = __attention.filter(|_| {
                                __int8_kv_layers.is_none_or(|kv| kv.contains(&l))
                            })?;
                            Some(if g == 0 { a.global() } else { a.base() })
                        })
                        .collect()
                };
                // The stores register with the device's allocator, whose KV growth maps them.
                let __int8_allocator = device.allocator.clone();
                // A step's row inputs, at the rows of the largest bucket the budget's cap keeps,
                // and its KV inputs: a slot mapping and a block table a KV-cache group, a row per
                // sequence, at most the serving batch, each the KV pool's row stride — the KV cap
                // rung it runs on, which the host pads every row to.
                let __tables = metal_input_tables(
                    device.metal_bucket_max_m,
                    ::scratchy_target_metal::interpreter::metal::KvGroups::from(num_kv_groups),
                    ::scratchy_target_metal::tape::ids::MaxBlocksPerSeq::from(
                        ctx.kv_cache.max_blocks_per_seq as u32,
                    ),
                    device.max_decode_rows,
                );
                // A DFlash2 drafter's: `ctx` lends it its rings.
                let __drafter = match __draft_rings.is_some() {
                    true => ::scratchy_target_metal::interpreter::metal::DrafterInputs::Held,
                    false => ::scratchy_target_metal::interpreter::metal::DrafterInputs::None,
                };
                // How the forwards one `Onto` plays come, stashed by the worker that plays them.
                let __onto_plays = device.onto_plays;
                let factory: ::scratchy_target_metal::interpreter::metal::RuntimeFactory<
                    <Weights as ::scratchy_target_metal::interpreter::metal::BakedBuckets>::Sets,
                > =
                    ::scratchy_target_metal::interpreter::metal::RuntimeFactory::new(move |dev, host| {
                        let mut alloc = |bytes: u64| {
                            use ::scratchy_target_metal::interpreter::metal::__re::MTLDevice as _;
                            dev.newBufferWithLength_options(
                                bytes.max(16) as usize,
                                MTLResourceOptions::StorageModeShared,
                            )
                            .expect("newBufferWithLength_options returned nil")
                        };
                        // Every KV layer's codes and scales at its class's geometry, and one
                        // scratch of the widest (`build_int8_provision`).
                        let __int8_prov = (<Weights as ::scratchy_forward_compiler::CanonicalParams>::KV_CODEC
                            .is_int8())
                        .then(|| {
                            // A head reading its target's KV binds its target's int8 store.
                            if #reads_target_kv {
                                return host.int8.clone().expect(
                                    "a head reading its target's int8 KV builds its pool in \
                                     its target's, which shares it",
                                );
                            }
                            ::scratchy_target_metal::kv_int8::build_int8_provision(
                                &__int8_allocator,
                                ::scratchy_target_metal::kv_int8::Int8Pool {
                                    layers: &__int8_layers,
                                    num_blocks: __int8_nb,
                                    blocks_per_chunk: ::scratchy_target_metal::interpreter::metal::BLOCKS_PER_CHUNK as usize,
                                },
                                host.kv_scratch.as_ref(),
                            )
                        });
                        ::scratchy_target_metal::interpreter::metal::RuntimeBindings {
                            // The buffers one forward's inputs are written into: one set a ring
                            // slot of the pool's commits, or the one its forwards played onto
                            // another's command buffer read, as its role is.
                            sets: ::scratchy_target_metal::interpreter::metal::InputSets::new(
                                |_| METAL_INPUT_SET.set(__tables, &mut alloc),
                            ),
                            onto_staging: METAL_INPUT_SET.onto_staging(
                                __tables,
                                __drafter,
                                __onto_plays,
                            ),
                            layer_to_group: kv_layer_to_group.clone(),
                            // Int8: when provisioned, every coded layer's KV points at
                            // the one fp16 scratch (the writers and the per-layer
                            // staging fill it). Dense, every layer uses the fp16 pool.
                            kv_cache_k: __int8_prov
                                .as_ref()
                                .map(|p| {
                                    (0..num_layers)
                                        .map(|l| if __int8_layers[l].is_some() {
                                            p.scratch.k_table.clone()
                                        } else {
                                            kv_k[l].clone()
                                        })
                                        .collect()
                                })
                                .unwrap_or_else(|| kv_k.clone()),
                            kv_cache_v: __int8_prov
                                .as_ref()
                                .map(|p| {
                                    (0..num_layers)
                                        .map(|l| if __int8_layers[l].is_some() {
                                            p.scratch.v_table.clone()
                                        } else {
                                            kv_v[l].clone()
                                        })
                                        .collect()
                                })
                                .unwrap_or_else(|| kv_v.clone()),
                            // Spans rope-on-read per-layer flag mirror.
                            // 16-byte placeholder here; the worker sizes
                            // it to the pool's num_blocks and binds it
                            // only on W::ROPE_ON_READ arches (the metal
                            // lowering omits the binding otherwise, so
                            // this is never read on the non-spans path).
                            block_unrotated_flags: (0..num_layers)
                                .map(|_| alloc(16))
                                .collect(),
                            int8: __int8_prov,
                            // GDN persistent state (per-layer).
                            gdn_state_conv: gdn_conv.clone(),
                            gdn_state_ssm: gdn_ssm.clone(),
                            gdn_lanes_conv: gdn_lanes_conv.clone(),
                            gdn_lanes_ssm: gdn_lanes_ssm.clone(),
                            // The rows a target captures for its DFlash2 drafter: every row of
                            // the largest bucket, a block a captured layer (16-byte floor on a
                            // model no drafter reads).
                            draft_capture: alloc(METAL_DRAFT_CAPTURE_BYTES),
                            // A DFlash2 drafter's buffers: its rings, the pool `ctx` lends (kept
                            // across forwards, pinned by it), the retained counts the device
                            // writes, and a cycle's outputs, sized for the largest bucket's lanes.
                            draft: __draft_rings.as_ref().map(|(keys, values, windows)| {
                                let (retained, outputs) = METAL_INPUT_SET.draft_outputs(&mut alloc);
                                ::scratchy_target_metal::interpreter::metal::DraftBindings {
                                    persistent: ::scratchy_target_metal::interpreter::metal::DraftRuntimeBuffers {
                                        ring_keys: keys.clone(),
                                        ring_values: values.clone(),
                                        windows: windows.clone(),
                                        retained,
                                        outputs,
                                    },
                                    // Its cycle inputs, sized for the largest bucket's lanes, in
                                    // each set.
                                    inputs: ::scratchy_target_metal::interpreter::metal::PerSet::new(
                                        |_| METAL_INPUT_SET.draft_inputs(&mut alloc),
                                    ),
                                }
                            }),
                        }
                    });
                ::scratchy_target_metal::interpreter::metal::MetalWorkerPool::for_buckets(
                    device.device.clone(),
                    wm,
                    &rope,
                    device.allocator.clone(),
                    &METAL_RUNGS,
                    factory,
                    // One worker.
                    ::core::num::NonZeroUsize::MIN,
                    // Target-reactive cap stashed on the device by the worker
                    // after `determine_available_memory`. Prunes the compiled
                    // ladder so the colored arena fits the KV budget.
                    device.metal_bucket_max_m,
                    // Runtime per-sequence block-table capacity, read off the KV
                    // pool: it picks the KV cap rung — none for a model reading no KV.
                    #pool_block_cap,
                    device.kv_addressing,
                    // The serving engine's batch, stashed by the worker: the decode split's
                    // partials are reserved for that many rows.
                    device.max_decode_rows,
                    // How its arena is shared with that of a model whose forwards never overlap
                    // its own: an MTP target holds its head's (a fact of the target, set before
                    // its first forward), a head runs in its target's (its device's).
                    ::scratchy_target_metal::interpreter::metal::ArenaShare::of(
                        wm.metal_guest.get(),
                        device.host.as_ref(),
                    ),
                    // Whether its owner reads the logits on the host (a draft model's seed).
                    device.terminal_reads,
                    &METAL_OFF_TAPE.select_rows,
                    // The most a deferred step stages, stashed by the worker that defers them.
                    device.deferred_staging,
                )
                .expect("MetalWorkerPool::for_buckets: pool init failed")
            })
        }

        /// The runtime inputs `ctx` carries for a forward on `pool` — a vision tower's of
        /// `num_tokens` patch rows; a decoder's step names its own tokens — handed to `run`: they
        /// borrow the host slices `ctx` holds and the recipes built here.
        ///
        /// # Safety
        /// Every view in `ctx` (the vision, hidden-state and embed inputs) points at host-visible
        /// memory of its size.
        #[cfg(scratchy_target = "metal")]
        unsafe fn with_forward_inputs<R>(
            stride: ::scratchy_target_metal::interpreter::metal::TokenStride,
            ctx: &crate::__gpu::ForwardCtx,
            num_tokens: u64,
            run: impl FnOnce(&::scratchy_target_metal::interpreter::metal::ForwardInputs<'_>) -> R,
        ) -> R {
            // The step's host input slices are ctx's: a decoder's step, cut to its shape at the
            // pool's block-table stride, or a tower's patch rows and their per-image bounds.
            let rows = match ctx.step {
                ::scratchy_target_metal::interpreter::metal::StepInputs::Tokens(step) => {
                    ::scratchy_target_metal::interpreter::metal::ForwardRows::Tokens(stride.tokens(step))
                }
                ::scratchy_target_metal::interpreter::metal::StepInputs::Patches { cu_seqlens } => {
                    ::scratchy_target_metal::interpreter::metal::ForwardRows::Patches {
                        rows: num_tokens as u32,
                        cu_seqlens,
                    }
                }
            };
            let cu_seqlens_q = rows.cu_seqlens_q();

            // The rows the forward samples, as its caller names them: the lm_head leaves their
            // logits at the front of its output, in order.
            let sampled_rows: &[u32] = ctx.sampled_rows;

            // GDN per-forward indices (hybrid arches): a `GdnSeqSlots` record — 6 i32s — per
            // seq, a step code per seq. `None` for non-hybrid arches.
            let gdn_state_indices = ctx.recurrent_state_indices;
            let gdn_is_fresh = ctx.recurrent_is_fresh;
            // Qwen2.5-VL windowed-attention externs (i32/u32 byte
            // views; `None` on non-windowed towers and text bodies).
            // A windowed tower's full-attention layers segment by its own `cu_seqlens_q`.
            let vision_cu_seqlens_full = ctx.vision_cu_seqlens_window.map(|_| cu_seqlens_q);
            let vision_cu_seqlens_window = ctx.vision_cu_seqlens_window.map(|tv| {
                ::std::slice::from_raw_parts(
                    tv.as_raw().raw_ptr() as *const u8,
                    tv.as_raw().size_bytes(),
                )
            });
            let vision_window_index = ctx.vision_window_index.map(|tv| {
                ::std::slice::from_raw_parts(
                    tv.as_raw().raw_ptr() as *const u8,
                    tv.as_raw().size_bytes(),
                )
            });
            let vision_reverse_indices = ctx.vision_reverse_indices.map(|tv| {
                ::std::slice::from_raw_parts(
                    tv.as_raw().raw_ptr() as *const u8,
                    tv.as_raw().size_bytes(),
                )
            });
            let vision_position_ids = ctx.vision_position_ids.map(|tv| {
                ::std::slice::from_raw_parts(
                    tv.as_raw().raw_ptr() as *const u8,
                    tv.as_raw().size_bytes(),
                )
            });
            // MRoPE (Qwen3.5-VL) only: build the per-token cos/sin override
            // table and read the tokens at identity positions; `None` (the tokens
            // as they are) on 1D-rope arches.
            #mrope_runtime_block
            let inputs = ::scratchy_target_metal::interpreter::metal::ForwardInputs {
                rows,
                // Block-diagonal span labels — wired from the request's block
                // annotations via ForwardCtx; `None` until that path is
                // populated (buffer stays zeroed ⇒ span mask inert).
                span_ids: ctx.span_ids,
                sampled_rows,
                gdn_state_indices,
                gdn_is_fresh,
                // The row inputs: each the model's set holds room for, `None` of each it holds
                // none of ([`RowInputs::forward_fields`]).
                #row_input_fields
                vision_cu_seqlens_full,
                vision_cu_seqlens_window,
                vision_window_index,
                vision_reverse_indices,
                vision_position_ids,
                draft: ctx.draft,
                device_inputs: ctx.device_inputs,
                deferred: ctx.deferred,
                reads: ctx.reads,
                backbone_rows: ctx.backbone_rows,
            };
            run(&inputs)
        }

        #metal_rope_recipe_fn

        #role_entries
    };

    let items = quote! {
        #[cfg(scratchy_target = "metal")]
        #resolver_tokens

        #[cfg(scratchy_target = "metal")]
        #binder

        #forward_table

        #metal_emission

        /// This variant's buckets, by the bounds each serves: what `scr model info` prints (through
        /// the inventory registry).
        #[cfg(scratchy_target = "metal")]
        pub fn dump() -> ::std::vec::Vec<::scratchy_forward_compiler::BucketDump> {
            FORWARD_TABLE.to_vec()
        }
    };
    ModelEmission {
        weights: (weights, weights_packed_rows),
        items,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A forward writes a row input exactly when its model's input set holds room for it — its
    /// write of each the set sizes, `None` of each it sizes none of — and the set's consts are the
    /// same bytes, in `InputSetLayout::of`'s order.
    #[test]
    fn a_forward_writes_exactly_the_row_inputs_its_set_sizes() {
        let bytes = RowInputs {
            vision_rope_freqs: 0,
            pixels: 2352,
            pos_embeds: 0,
            target_hidden: 0,
            mm_embeds: 4096,
            mm_dst_rows: 0,
            mrope_cos_sin: 256,
        };
        let write = |name: &str| {
            let name = format_ident!("write_{name}");
            quote!(#name())
        };
        let writes = RowInputs {
            vision_rope_freqs: write("vision_rope_freqs"),
            pixels: write("pixels"),
            pos_embeds: write("pos_embeds"),
            target_hidden: write("target_hidden"),
            mm_embeds: write("mm_embeds"),
            mm_dst_rows: write("mm_dst_rows"),
            mrope_cos_sin: write("mrope_cos_sin"),
        };
        let want = quote! {
            vision_rope_freqs: ::core::option::Option::None,
            pixels: write_pixels(),
            pos_embeds: ::core::option::Option::None,
            target_hidden: ::core::option::Option::None,
            mm_embeds: write_mm_embeds(),
            mm_dst_rows: ::core::option::Option::None,
            mrope_cos_sin: write_mrope_cos_sin(),
        };
        assert_eq!(bytes.forward_fields(writes).to_string(), want.to_string());
        assert_eq!(
            bytes.layout_args().to_string(),
            quote!(0, 2352, 0, 0, 4096, 0, 256,).to_string()
        );
    }
}
