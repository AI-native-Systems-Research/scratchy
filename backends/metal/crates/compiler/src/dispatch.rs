// SPDX-License-Identifier: Apache-2.0
//! METAL'S LOADED-MODEL SURFACE FOR ONE ARCH: the arch's `Weights` enum's `MetalWeights` impl —
//! each variant's entry points as its role has them (`MetalWeights::forwards`) — its metal
//! registry rows, and its `scr model info` dump registration.

use proc_macro2::TokenStream;
use quote::quote;
use scratchy_forward_compiler_macro::target::DispatchCx;
use syn::Ident;

/// One compiled model of the arch: its `Weights` variant, its module, its config stem and its
/// tensor-parallel world.
struct Arm {
    variant_ident: Ident,
    model_ident: Ident,
    source_stem: String,
    tp_world_size: u8,
}

/// The arch's loaded-model surface on metal.
pub(crate) fn emit(cx: &DispatchCx<'_>) -> TokenStream {
    let arms: Vec<Arm> = (cx.variants.iter().zip(cx.models))
        .map(
            |((variant_ident, model_ident), (source_stem, tp_world_size))| Arm {
                variant_ident: variant_ident.clone(),
                model_ident: model_ident.clone(),
                source_stem: source_stem.clone(),
                tp_world_size: *tp_world_size,
            },
        )
        .collect();
    let arch_name_lit = proc_macro2::Literal::string(cx.arch_name);
    // Per-variant `ScratchyWeights::kv_codec()` / `kv_cache_layers()` arms:
    // each reads its own module's `CanonicalParams` const, so the dispatcher
    // keeps no second record of it.
    let canonical_const_arms = |konst: proc_macro2::TokenStream| -> Vec<proc_macro2::TokenStream> {
        arms.iter()
            .map(|a| {
                let variant_ident = a.variant_ident.clone();
                let model_ident = &a.model_ident;
                quote! {
                    Weights::#variant_ident(_) => <#model_ident::Weights as
                        ::scratchy_forward_compiler::CanonicalParams>::#konst,
                }
            })
            .collect()
    };
    // The KV codec's arms mint metal's own codec type in a `const` block, so a float8 model is a
    // build error by name ([`scratchy_target_metal::MetalKvCodec::of`]), never a runtime arm.
    let kv_codec_arms: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let variant_ident = a.variant_ident.clone();
            let model_ident = &a.model_ident;
            quote! {
                Weights::#variant_ident(_) => const {
                    ::scratchy_target_metal::MetalKvCodec::of(<#model_ident::Weights as
                        ::scratchy_forward_compiler::CanonicalParams>::KV_CODEC)
                },
            }
        })
        .collect();
    let kv_cache_layers_arms = canonical_const_arms(quote! { KV_CACHE_LAYERS });

    let metal_rope_rows_arms: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let variant_ident = a.variant_ident.clone();
            let model_ident = &a.model_ident;
            quote! {
                Weights::#variant_ident(_) => #model_ident::metal_rope_recipe(
                    ::scratchy_target_metal::interpreter::metal::Positions::Flat(positions),
                ),
            }
        })
        .collect();

    // Per-variant entry points, as each one's role has them: its module's `forwards`.
    let forwards_arms: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let variant_ident = a.variant_ident.clone();
            let model_ident = &a.model_ident;
            quote! {
                Weights::#variant_ident(w) => #model_ident::forwards(w),
            }
        })
        .collect();

    // Per-variant `CanonicalParams::ACT_DTYPE` reads.
    let metal_dtype_arms: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let variant_ident = a.variant_ident.clone();
            let model_ident = &a.model_ident;
            quote! {
                Weights::#variant_ident(_) => <#model_ident::Weights as
                    ::scratchy_forward_compiler::CanonicalParams>::ACT_DTYPE,
            }
        })
        .collect();

    // Per-variant `METAL_OFF_TAPE` reads: each model's baked argmax / grammar
    // mask / sampler kernels.
    let metal_off_tape_arms: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let variant_ident = a.variant_ident.clone();
            let model_ident = &a.model_ident;
            quote! {
                Weights::#variant_ident(_) => &#model_ident::METAL_OFF_TAPE,
            }
        })
        .collect();

    // Per-variant: make each model's resident pool hold a guest's arena, before it is built.
    let metal_host_arms: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let variant_ident = a.variant_ident.clone();
            quote! {
                Weights::#variant_ident(w) => ::scratchy_target_metal::interpreter::metal::host_guest(
                    &w.metal_pool,
                    &w.metal_guest,
                    guest,
                ),
            }
        })
        .collect();

    // Per-variant: the packed codes each model lends a head, as its load stored them.
    let metal_lent_codes_arms: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let variant_ident = a.variant_ident.clone();
            let model_ident = &a.model_ident;
            quote! {
                Weights::#variant_ident(w) => <#model_ident::Weights as
                    ::scratchy_target_metal::interpreter::metal::BindSources>::lent_codes(w),
            }
        })
        .collect();

    // Per-variant `METAL_RUNGS` reads: each model's baked tape rungs.
    let metal_inputs_arms: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let variant_ident = a.variant_ident.clone();
            let model_ident = &a.model_ident;
            quote! {
                Weights::#variant_ident(_) => (
                    &#model_ident::METAL_INPUT_SET,
                    #model_ident::metal_input_tables(bucket_cap, groups, stride, decode_rows),
                ),
            }
        })
        .collect();

    let metal_rungs_arms: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let variant_ident = a.variant_ident.clone();
            let model_ident = &a.model_ident;
            quote! {
                Weights::#variant_ident(_) => &#model_ident::METAL_RUNGS,
            }
        })
        .collect();

    // Per-variant `(stem, dump_fn)` rows for the backbone-dump
    // registry. Each variant's `mod <model_ident>` emits a
    // `pub fn dump() -> Vec<BucketDump>`; here we name them so a
    // single `BackboneDumpRegistration` per arch can iterate them.
    // Iterates over EVERY (model, tp) tuple — `scr model info`
    // shows each tp variant separately (the per-tp module's `dump()`
    // reflects the sharded canonical's bucket layout).
    let dump_rows: Vec<proc_macro2::TokenStream> = arms
        .iter()
        .map(|a| {
            let model_ident = &a.model_ident;
            let stem_lit = proc_macro2::Literal::string(&a.source_stem);
            let tp_lit = proc_macro2::Literal::u8_unsuffixed(a.tp_world_size);
            quote! {
                ::scratchy_forward_compiler::VariantDump {
                    variant_stem: #stem_lit,
                    tp_world_size: #tp_lit,
                    buckets: #model_ident::dump(),
                }
            }
        })
        .collect();

    // One `MetalArchRegistration` per tensor-parallel world the arch compiled, each wrapping the
    // shared `ArchRegistration` over `dyn MetalWeights`. The submit! block is a static initializer,
    // walked once at runtime by `try_load(arch_hint, tp_world_size)`.
    let inventory_submits: Vec<proc_macro2::TokenStream> =
        (cx.arch_rows)(quote! { ::scratchy_target_metal::MetalWeights })
            .into_iter()
            .map(|metal_row| {
                quote! {
                    #[cfg(scratchy_target = "metal")]
                    ::scratchy_forward_compiler::inventory::submit! {
                        ::scratchy_target_metal::MetalArchRegistration(#metal_row)
                    }
                }
            })
            .collect();

    quote! {
        #[cfg(scratchy_target = "metal")]
        impl ::scratchy_target_metal::MetalWeights for Weights {
            fn kv_codec(&self) -> ::scratchy_target_metal::MetalKvCodec {
                match self {
                    #(#kv_codec_arms)*
                }
            }

            fn kv_cache_layers(&self) -> ::core::option::Option<&'static [u32]> {
                match self {
                    #(#kv_cache_layers_arms)*
                }
            }

            unsafe fn forward_backbone(
                &self,
                ctx: crate::__gpu::ForwardCtxHandle<'_>,
                device: crate::__gpu::ForwardDeviceHandle<'_>,
                num_tokens: u64,
            ) -> crate::__gpu::OwnedTensor {
                    {
                    let _ = (ctx, device, num_tokens);
                    unimplemented!(
                        "metal forward_backbone — pipeline-parallel intermediate \
                         ranks aren't supported on metal yet (no PP fanout)"
                    )
                }
            }


            fn metal_dtype(&self) -> ::scratchy_target_metal::interpreter::metal::MetalDtype {
                match self {
                    #(#metal_dtype_arms)*
                }
            }

            fn metal_off_tape(
                &self,
            ) -> &'static (dyn ::core::any::Any + ::core::marker::Send + ::core::marker::Sync) {
                match self {
                    #(#metal_off_tape_arms)*
                }
            }

            fn metal_rungs(
                &self,
            ) -> &'static (dyn ::core::any::Any + ::core::marker::Send + ::core::marker::Sync) {
                match self {
                    #(#metal_rungs_arms)*
                }
            }

            fn metal_inputs(
                &self,
                bucket_cap: ::core::option::Option<u32>,
                groups: ::scratchy_target_metal::interpreter::metal::KvGroups,
                stride: ::scratchy_target_metal::tape::ids::MaxBlocksPerSeq,
                decode_rows: ::core::option::Option<::scratchy_target_metal::tape::ids::DecodeRows>,
            ) -> (
                &'static ::scratchy_target_metal::interpreter::metal::InputSetLayout,
                ::scratchy_target_metal::interpreter::metal::InputTables,
            ) {
                match self {
                    #(#metal_inputs_arms)*
                }
            }

            fn metal_host(
                &self,
                guest: ::std::boxed::Box<dyn ::core::any::Any>,
            ) -> ::core::result::Result<(), ::std::string::String> {
                match self {
                    #(#metal_host_arms)*
                }
            }

            fn metal_lent_codes(
                &self,
            ) -> ::std::vec::Vec<(
                &'static str,
                ::scratchy_target_metal::GpuTensor<::scratchy_target_metal::MetalHome>,
            )> {
                match self {
                    #(#metal_lent_codes_arms)*
                }
            }

            fn metal_rope_rows<'p>(
                &self,
                positions: &'p [u32],
            ) -> ::core::option::Option<::scratchy_target_metal::interpreter::metal::RopeRows<'p>> {
                match self {
                    #(#metal_rope_rows_arms)*
                }
            }

            fn forwards(&self) -> ::scratchy_target_metal::Forwards<'_> {
                match self {
                    #(#forwards_arms)*
                }
            }
        }

        // One target registry row per distinct tp value across
        // the compiled (variant, tp) tuples. Each closure passes its
        // own tp constant into `Weights::load(...)` so the matching
        // arm there walks only the tp-N variants. Only tp = 1 is
        // emitted, so this expands to a single submission with
        // `tp_world_size: 1u8`.
        #(#inventory_submits)*

        // One `BackboneDumpRegistration` per arch, fanning out over
        // every (model, tp) variant via `dump_rows`. Independent of
        // the per-tp registry rows above — `scr model
        // info` walks this registry separately, with no runtime GPU
        // or weight loading. Gated on either backend feature so the
        // metal CLI sees compiled-in metal arches too.
        #[cfg(scratchy_target = "metal")]
        ::scratchy_forward_compiler::inventory::submit! {
            ::scratchy_forward_compiler::BackboneDumpRegistration {
                arch_name: #arch_name_lit,
                dump_all: || vec![ #(#dump_rows),* ],
            }
        }
    }
}
